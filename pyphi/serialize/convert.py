"""Convert between PyPhi domain objects and their msgspec schema Structs.

Two registries map a domain type to its encoder and a schema Struct type to its
decoder. Each serializable type adds one ``_register_<type>()`` populating both
registries, invoked on first use via ``_ensure_registered()``.
"""

import ast
import contextvars
import math
import threading
from collections.abc import Callable
from collections.abc import Iterable
from decimal import Decimal
from decimal import InvalidOperation
from itertools import chain
from typing import Any

import msgspec
import numpy as np

from pyphi.direction import Direction

from . import arrays
from . import frames
from . import schema

_ENCODERS: dict[type, Callable[[Any], Any]] = {}  # domain type   -> encode
_DECODERS: dict[type, Callable[[Any], Any]] = {}  # schema Struct  -> decode


def to_schema(obj: Any) -> Any:
    _ensure_registered()
    encode = _ENCODERS.get(type(obj))
    if encode is None:
        # A φ value stored as a native float serializes as-is (msgspec handles
        # it), so it needs no schema Struct.
        if type(obj) is float:
            return obj
        from pyphi.models.ces import StructureView

        if isinstance(obj, StructureView):
            raise NotImplementedError(obj._not_serializable_message())
        raise TypeError(f"No serializer registered for {type(obj).__name__}")
    return encode(obj)


def from_schema(struct: Any) -> Any:
    _ensure_registered()
    decode = _DECODERS.get(type(struct))
    if decode is None:
        # A native float decoded from a φ position round-trips unchanged.
        if type(struct) is float:
            return struct
        raise TypeError(f"No deserializer registered for {type(struct).__name__}")
    return decode(struct)


def _enc_optional(obj: Any) -> Any:
    """Encode a nested domain object that may be ``None``."""
    return to_schema(obj) if obj is not None else None


def _enc_peers(
    owner: Any,
    ties: Iterable[Any] | None,
    encoder: Callable[..., Any],
    *,
    include_peers: bool,
) -> tuple[Any, ...]:
    """Encode cyclic tie peers excluding ``owner``, suppressing peer recursion."""
    if not include_peers or not ties:
        return ()
    return tuple(encoder(t, include_peers=False) for t in ties if t is not owner)


def _wire_tie_peers(
    owner: Any,
    peer_structs: Iterable[Any],
    decoder: Callable[[Any], Any],
    attach: str | Callable[[Any, Any], None],
    *,
    as_list: bool = False,
    include_owner: bool = True,
) -> None:
    """Decode tie peers and point ``owner`` and every peer at the shared tie group."""
    peers = tuple(decoder(p) for p in peer_structs)
    members = (owner, *peers) if include_owner else peers
    tied: Any = list(members) if as_list else members
    if isinstance(attach, str):
        setattr(owner, attach, tied)
        for peer in peers:
            setattr(peer, attach, tied)
    else:
        attach(owner, tied)
        for peer in peers:
            attach(peer, tied)


# Document label frame. dumps()/loads() establish these contexts; encoders
# and decoders resolve per-object labels against them. Outside a document
# context (a direct to_schema/from_schema call), labels stay per-object.
_ENC_FRAME: contextvars.ContextVar[list | None] = contextvars.ContextVar(
    "_ENC_FRAME", default=None
)
_DEC_FRAME: contextvars.ContextVar[Any] = contextvars.ContextVar(
    "_DEC_FRAME", default=None
)


def _enc_labels(labels: Any) -> Any:
    """Encode a ``node_labels`` attribute against the document frame.

    The first labeled object claims the frame and writes ``None`` into its
    own struct; labels equal to the frame also write ``None``; labels that
    differ are written per-object. Inside a document, ``None`` labels are
    written as the explicit no-labels marker so decode does not attach the
    frame to an object that genuinely carried no labels.
    """
    holder = _ENC_FRAME.get()
    if labels is None:
        return None if holder is None else schema.NoNodeLabelsSchema()
    encoded = to_schema(labels)
    if holder is None:
        return encoded
    if holder[0] is None:
        holder[0] = encoded
        return None
    if encoded == holder[0]:
        return None
    return encoded


def _dec_labels(stored: Any) -> Any:
    """Resolve labels: the object's own stored labels, else the frame.

    The explicit no-labels marker resolves to ``None`` regardless of the
    frame.
    """
    if type(stored) is schema.NoNodeLabelsSchema:
        return None
    if stored is not None:
        return from_schema(stored)
    return _DEC_FRAME.get()


def encode_document(obj: Any) -> tuple[Any, Any]:
    """Encode ``obj`` to a payload struct plus the claimed label frame."""
    holder: list = [None]
    token = _ENC_FRAME.set(holder)
    try:
        payload = to_schema(obj)
    finally:
        _ENC_FRAME.reset(token)
    return payload, holder[0]


def decode_document(payload: Any, frame: Any, node_labels: Any = None) -> Any:
    """Decode ``payload`` under a document label frame.

    ``frame`` is the document's stored ``NodeLabelsSchema`` (or ``None``);
    ``node_labels`` is a caller-supplied domain ``NodeLabels`` that
    replaces it.
    """
    resolved = node_labels
    if resolved is None and frame is not None:
        resolved = from_schema(frame)
    token = _DEC_FRAME.set(resolved)
    try:
        return from_schema(payload)
    finally:
        _DEC_FRAME.reset(token)


def _dec_optional(struct: Any) -> Any:
    """Decode a nested schema struct that may be ``None``."""
    return from_schema(struct) if struct is not None else None


def _dec_positions(values: Iterable[Any], size: int, field: str) -> tuple[int, ...]:
    """Check stored references into a sequence of ``size`` items.

    A document refers to an item of an already decoded sequence by its
    position. Python accepts a negative position and reads it from the end,
    so an unchecked reference can resolve to an item other than the one the
    writer meant, without an error.

    Parameters
    ----------
    values : Iterable[Any]
        The stored positions.
    size : int
        The length of the sequence they refer into.
    field : str
        The wire field that holds them, for the error message.

    Returns
    -------
    tuple[int, ...]
        The positions, unchanged.

    Raises
    ------
    ValueError
        If a value is not an integer in ``range(size)``, or a position
        occurs more than once.
    """
    positions = tuple(values)
    for position in positions:
        if type(position) is not int or not 0 <= position < size:
            raise ValueError(
                f"{field} holds {position!r}, which is not a position in a "
                f"sequence of {size} items"
            )
    if len(set(positions)) != len(positions):
        raise ValueError(f"{field} repeats a position: {list(positions)}")
    return positions


def _dec_cut_indices(values: Any, field: str) -> tuple[int, ...]:
    """Check the unit indices that label the axes of a stored cut matrix.

    Raises
    ------
    ValueError
        If an index is not a non-negative integer, or occurs more than once.
    """
    indices = tuple(values)
    if any(type(index) is not int or index < 0 for index in indices):
        raise ValueError(f"{field} holds a value that is not a unit index: {indices}")
    if len(set(indices)) != len(indices):
        raise ValueError(f"{field} repeats a unit index: {indices}")
    return indices


def _dec_cut_matrix(data: bytes, n_units: int, field: str) -> np.ndarray:
    """Decode the severance matrix of a cut over ``n_units`` units.

    Raises
    ------
    ValueError
        If the array is not ``n_units`` by ``n_units``, or has an entry
        other than 0 and 1.
    """
    matrix = arrays.bytes_to_array(data)
    if matrix.shape != (n_units, n_units):
        raise ValueError(
            f"{field} has shape {matrix.shape}; a cut over {n_units} units has "
            f"shape {(n_units, n_units)}"
        )
    if not np.isin(matrix, (0, 1)).all():
        raise ValueError(f"{field} has an entry other than 0 and 1")
    return matrix


def _dec_set_partition(blocks: Any, n_units: int, field: str) -> list[list[int]]:
    """Decode the blocks of a set partition of ``range(n_units)``.

    Raises
    ------
    ValueError
        If a block is empty, or the blocks do not hold each position in
        ``range(n_units)`` exactly once.
    """
    decoded = [list(block) for block in blocks]
    if not all(decoded):
        raise ValueError(f"{field} has an empty block")
    covered = _dec_positions(chain.from_iterable(decoded), n_units, field)
    if len(covered) != n_units:
        raise ValueError(
            f"{field} covers {len(covered)} of the {n_units} positions it partitions"
        )
    return decoded


def _register_direction() -> None:
    _ENCODERS[Direction] = lambda d: schema.DirectionSchema(name=d.name)
    _DECODERS[schema.DirectionSchema] = lambda s: Direction[s.name]


def _register_distance_result() -> None:
    from pyphi.measures.distribution import DistanceResult

    _ENCODERS[DistanceResult] = lambda r: schema.DistanceResultSchema(
        value=float(r), aux=r._public_aux_data()
    )

    def decode(s: schema.DistanceResultSchema) -> DistanceResult:
        # Auxiliary data becomes attributes of the result. The encoder writes
        # only public names from the instance, so any other key (a private
        # name, or one that would replace a method or property of the class)
        # did not come from a saved result.
        for key in s.aux:
            if not key.isidentifier() or key.startswith("_"):
                raise ValueError(
                    f"aux of a distance result has the key {key!r}, which is "
                    "not a public attribute name"
                )
            if hasattr(DistanceResult, key):
                raise ValueError(
                    f"aux of a distance result has the key {key!r}, which "
                    "names an attribute of the result class"
                )
        return DistanceResult(s.value, **s.aux)

    _DECODERS[schema.DistanceResultSchema] = decode


def _register_node_labels() -> None:
    from pyphi.labels import NodeLabels

    _ENCODERS[NodeLabels] = lambda n: schema.NodeLabelsSchema(
        labels=tuple(n.labels), node_indices=tuple(n.node_indices)
    )
    _DECODERS[schema.NodeLabelsSchema] = lambda s: NodeLabels(s.labels, s.node_indices)


def _encode_state_spec(spec: Any, *, include_peers: bool) -> Any:
    # Tie tri-state: None = ties never computed (or suppressed for a peer);
    # () = computed with no peers (the tie family is just this spec);
    # otherwise the peer tuple. The domain tie family always contains the
    # spec itself, so the decoder prepends the instance. The family may hold
    # an equal copy of the spec rather than the spec, so peers are told apart
    # by value.
    peers: tuple | None = None
    if include_peers and spec.ties:
        selected = (tuple(spec.purview), tuple(spec.state))
        peers = tuple(
            _encode_state_spec(t, include_peers=False)
            for t in spec.ties
            if (tuple(t.purview), tuple(t.state)) != selected
        )
    return schema.StateSpecificationSchema(
        direction=schema.DirectionSchema(name=spec.direction.name),
        purview=tuple(spec.purview),
        state=tuple(spec.state),
        intrinsic_specification=to_schema(spec.intrinsic_specification),
        repertoire=arrays.array_to_bytes(np.asarray(spec.repertoire)),
        unconstrained_repertoire=arrays.array_to_bytes(
            np.asarray(spec.unconstrained_repertoire)
        ),
        tie_peers=peers,
        runner_up_state=_opt_tuple(spec.runner_up_state),
        runner_up_intrinsic_specification=_enc_optional(
            spec.runner_up_intrinsic_specification
        ),
        node_labels=_enc_labels(spec.node_labels),
    )


def _decode_state_spec(struct: Any) -> Any:
    from pyphi.models.state_specification import StateSpecification

    instance = StateSpecification(
        direction=from_schema(struct.direction),
        purview=tuple(struct.purview),
        state=tuple(struct.state),
        intrinsic_specification=from_schema(
            _renamed(struct.intrinsic_specification, struct.intrinsic_information)
        ),
        repertoire=arrays.bytes_to_array(struct.repertoire),
        unconstrained_repertoire=arrays.bytes_to_array(struct.unconstrained_repertoire),
        runner_up_state=_opt_tuple(struct.runner_up_state),
        runner_up_intrinsic_specification=_dec_optional(
            _renamed(
                struct.runner_up_intrinsic_specification,
                struct.runner_up_intrinsic_information,
            )
        ),
    )
    instance.node_labels = _dec_labels(struct.node_labels)
    if struct.tie_peers is not None:
        _wire_tie_peers(
            instance, struct.tie_peers, _decode_state_spec, StateSpecification.set_ties
        )
    return instance


def _register_state_specification() -> None:
    from pyphi.models.state_specification import StateSpecification

    _ENCODERS[StateSpecification] = lambda s: _encode_state_spec(s, include_peers=True)
    _DECODERS[schema.StateSpecificationSchema] = _decode_state_spec


def _register_system_state_specification() -> None:
    from pyphi.models.state_specification import SystemStateSpecification

    _ENCODERS[SystemStateSpecification] = lambda s: (
        schema.SystemStateSpecificationSchema(
            cause=_enc_optional(s.cause),
            effect=_enc_optional(s.effect),
        )
    )
    _DECODERS[schema.SystemStateSpecificationSchema] = lambda s: (
        SystemStateSpecification(
            cause=_dec_optional(s.cause),
            effect=_dec_optional(s.effect),
        )
    )


def _register_part() -> None:
    from pyphi.models.partitions import Part

    _ENCODERS[Part] = lambda p: schema.PartSchema(
        mechanism=tuple(p.mechanism),
        purview=tuple(p.purview),
        node_labels=_enc_labels(p.node_labels),
    )
    _DECODERS[schema.PartSchema] = lambda s: Part(
        tuple(s.mechanism), tuple(s.purview), node_labels=_dec_labels(s.node_labels)
    )


def _register_null_cut() -> None:
    from pyphi.models.partitions import NullCut

    _ENCODERS[NullCut] = lambda c: schema.NullCutSchema(
        indices=tuple(c.indices), node_labels=_enc_labels(c.node_labels)
    )
    _DECODERS[schema.NullCutSchema] = lambda s: NullCut(
        tuple(s.indices), _dec_labels(s.node_labels)
    )


def _register_directed_bipartition() -> None:
    from pyphi.models.partitions import DirectedBipartition

    _ENCODERS[DirectedBipartition] = lambda p: schema.DirectedBipartitionSchema(
        direction=schema.DirectionSchema(name=p.direction.name),
        from_nodes=tuple(p.from_nodes),
        to_nodes=tuple(p.to_nodes),
        node_labels=_enc_labels(p.node_labels),
    )
    _DECODERS[schema.DirectedBipartitionSchema] = lambda s: DirectedBipartition(
        from_schema(s.direction),
        tuple(s.from_nodes),
        tuple(s.to_nodes),
        _dec_labels(s.node_labels),
    )


def _register_joint_partition() -> None:
    from pyphi.models.partitions import JointPartition

    _ENCODERS[JointPartition] = lambda p: schema.JointPartitionSchema(
        parts=tuple(to_schema(part) for part in p.parts),
        node_labels=_enc_labels(p.node_labels),
    )
    _DECODERS[schema.JointPartitionSchema] = lambda s: JointPartition(
        *(from_schema(p) for p in s.parts),
        node_labels=_dec_labels(s.node_labels),
    )


def _register_joint_bipartition() -> None:
    from pyphi.models.partitions import JointBipartition

    _ENCODERS[JointBipartition] = lambda p: schema.JointBipartitionSchema(
        part0=to_schema(p[0]),
        part1=to_schema(p[1]),
        node_labels=_enc_labels(p.node_labels),
    )
    _DECODERS[schema.JointBipartitionSchema] = lambda s: JointBipartition(
        from_schema(s.part0),
        from_schema(s.part1),
        node_labels=_dec_labels(s.node_labels),
    )


def _register_joint_tripartition() -> None:
    from pyphi.models.partitions import JointTripartition

    _ENCODERS[JointTripartition] = lambda p: schema.JointTripartitionSchema(
        parts=tuple(to_schema(part) for part in p.parts),
        node_labels=_enc_labels(p.node_labels),
    )
    _DECODERS[schema.JointTripartitionSchema] = lambda s: JointTripartition(
        *(from_schema(p) for p in s.parts),
        node_labels=_dec_labels(s.node_labels),
    )


def _register_directed_joint_partition() -> None:
    from pyphi.models.partitions import DirectedJointPartition

    _ENCODERS[DirectedJointPartition] = lambda p: schema.DirectedJointPartitionSchema(
        direction=schema.DirectionSchema(name=p.direction.name),
        partition=to_schema(p.partition),
        node_labels=_enc_labels(p.node_labels),
    )
    _DECODERS[schema.DirectedJointPartitionSchema] = lambda s: DirectedJointPartition(
        from_schema(s.direction),
        from_schema(s.partition),
        _dec_labels(s.node_labels),
    )


def _register_edge_cut() -> None:
    from pyphi.models.partitions import EdgeCut

    _ENCODERS[EdgeCut] = lambda c: schema.EdgeCutSchema(
        node_indices=tuple(c.node_indices),
        cut_matrix=arrays.array_to_bytes(np.asarray(c._cut_matrix)),
        node_labels=_enc_labels(c.node_labels),
    )

    def decode(s: schema.EdgeCutSchema) -> EdgeCut:
        node_indices = _dec_cut_indices(s.node_indices, "node_indices of an edge cut")
        return EdgeCut(
            node_indices,
            _dec_cut_matrix(
                s.cut_matrix, len(node_indices), "cut_matrix of an edge cut"
            ),
            _dec_labels(s.node_labels),
        )

    _DECODERS[schema.EdgeCutSchema] = decode


def _register_complete_edge_cut() -> None:
    from pyphi.models.partitions import TotalCut

    _ENCODERS[TotalCut] = lambda c: schema.TotalCutSchema(
        node_indices=tuple(c.node_indices),
        node_labels=_enc_labels(c.node_labels),
    )
    _DECODERS[schema.TotalCutSchema] = lambda s: TotalCut(
        _dec_cut_indices(s.node_indices, "node_indices of a total cut"),
        _dec_labels(s.node_labels),
    )


def _register_directed_set_partition() -> None:
    from pyphi.models.partitions import DirectedSetPartition

    _ENCODERS[DirectedSetPartition] = lambda c: schema.DirectedSetPartitionSchema(
        node_indices=tuple(c.node_indices),
        cut_matrix=arrays.array_to_bytes(np.asarray(c._cut_matrix)),
        set_partition=tuple(tuple(part) for part in c.set_partition),
        node_labels=_enc_labels(c.node_labels),
    )

    def decode(s: schema.DirectedSetPartitionSchema) -> DirectedSetPartition:
        kind = "a directed set partition"
        node_indices = _dec_cut_indices(s.node_indices, f"node_indices of {kind}")
        n_units = len(node_indices)
        return DirectedSetPartition(
            node_indices=node_indices,
            cut_matrix=_dec_cut_matrix(s.cut_matrix, n_units, f"cut_matrix of {kind}"),
            # The blocks hold positions into ``node_indices``.
            set_partition=_dec_set_partition(
                s.set_partition, n_units, f"set_partition of {kind}"
            ),
            node_labels=_dec_labels(s.node_labels),
        )

    _DECODERS[schema.DirectedSetPartitionSchema] = decode


def _enc_array(arr: Any) -> Any:
    """Encode an optional numpy array to ``.npy`` bytes (``None`` stays ``None``)."""
    return arrays.array_to_bytes(np.asarray(arr)) if arr is not None else None


def _dec_array(data: Any) -> Any:
    """Decode optional ``.npy`` bytes to a numpy array (``None`` stays ``None``)."""
    return arrays.bytes_to_array(data) if data is not None else None


def _opt_tuple(values: Any) -> Any:
    return tuple(values) if values is not None else None


def _renamed(value: Any, rc_value: Any) -> Any:
    """The value of a renamed field: ``rc_value``, stored under the name
    2.0.0rc1 to rc3 wrote, when present, else ``value``."""
    return value if rc_value is msgspec.UNSET else rc_value


def _encode_ria(ria: Any, *, include_peers: bool) -> Any:
    return schema.RIASchema(
        phi=to_schema(ria.phi),
        direction=schema.DirectionSchema(name=ria.direction.name),
        mechanism=tuple(ria.mechanism),
        mechanism_state=_opt_tuple(ria.mechanism_state),
        purview=tuple(ria.purview),
        current_state=_opt_tuple(ria.current_state),
        partition=to_schema(ria.partition),
        repertoire=_enc_array(ria.repertoire),
        partitioned_repertoire=_enc_array(ria.partitioned_repertoire),
        specified_state=_enc_optional(ria.specified_state),
        node_labels=_enc_labels(ria.node_labels),
        partition_tie_peers=_enc_peers(
            ria, ria._partition_ties, _encode_ria, include_peers=include_peers
        ),
        state_tie_peers=_enc_peers(
            ria, ria._state_ties, _encode_ria, include_peers=include_peers
        ),
        partition_margin=_enc_optional(ria.partition_margin),
        signed_phi=_enc_optional(ria.signed_phi),
        selectivity=ria.selectivity,
        reasons=_enc_reasons(ria.reasons),
        signed_normalized_phi=ria.signed_normalized_phi,
    )


def _decode_ria(struct: Any) -> Any:
    from pyphi.models.ria import RepertoireIrreducibilityAnalysis

    instance = RepertoireIrreducibilityAnalysis(
        phi=from_schema(struct.phi),
        direction=from_schema(struct.direction),
        mechanism=tuple(struct.mechanism),
        purview=tuple(struct.purview),
        partition=from_schema(struct.partition),
        repertoire=_dec_array(struct.repertoire),
        partitioned_repertoire=_dec_array(struct.partitioned_repertoire),
        specified_state=_dec_optional(struct.specified_state),
        mechanism_state=_opt_tuple(struct.mechanism_state),
        current_state=_opt_tuple(_renamed(struct.current_state, struct.purview_state)),
        node_labels=_dec_labels(struct.node_labels),
        partition_margin=_dec_optional(struct.partition_margin),
        signed_phi=_dec_optional(struct.signed_phi),
        selectivity=struct.selectivity,
        reasons=_dec_reasons(struct.reasons),
    )
    # The constructor recomputes normalized phi from the AMBIENT config's
    # distinction_phi_normalization, which need not be the scheme the value
    # was computed under. Restore the stored value instead; files written
    # before the field existed (None) keep the recomputed fallback.
    if struct.signed_normalized_phi is not None:
        from pyphi import utils as _utils

        instance._signed_normalized_phi = float(struct.signed_normalized_phi)
        instance._normalized_phi = float(
            _utils.positive_part(struct.signed_normalized_phi)
        )
    if struct.partition_tie_peers:
        _wire_tie_peers(
            instance, struct.partition_tie_peers, _decode_ria, "_partition_ties"
        )
    if struct.state_tie_peers:
        _wire_tie_peers(instance, struct.state_tie_peers, _decode_ria, "_state_ties")
    return instance


def _register_ria() -> None:
    from pyphi.models.ria import RepertoireIrreducibilityAnalysis

    _ENCODERS[RepertoireIrreducibilityAnalysis] = lambda r: _encode_ria(
        r, include_peers=True
    )
    _DECODERS[schema.RIASchema] = _decode_ria


def _mice_struct_cls(mice: Any) -> Any:
    from pyphi.models.mice import MaximallyIrreducibleCause
    from pyphi.models.mice import MaximallyIrreducibleEffect

    if isinstance(mice, MaximallyIrreducibleCause):
        return schema.MICECauseSchema
    if isinstance(mice, MaximallyIrreducibleEffect):
        return schema.MICEEffectSchema
    return schema.MICESchema


def _encode_mice(mice: Any, struct_cls: Any, *, include_peers: bool = True) -> Any:
    # Purview ties are tri-state: None = never computed; () = computed with
    # no ties; otherwise the tie tuple's members excluding this MICE, each
    # encoded with its own tie field suppressed (a member's tie tuple
    # contains it, so recursing into peers' ties would never terminate).
    # A MICE need not be a member of its own tie tuple (state- and
    # partition-tie MICE carry the winner's tuple), so membership is stored
    # alongside the peers: the decoder prepends the instance only when it
    # was a member.
    peers: tuple | None = None
    member = True
    if mice._purview_ties is not None:
        member = any(t is mice for t in mice._purview_ties)
        peers = (
            tuple(
                _encode_mice(t, _mice_struct_cls(t), include_peers=False)
                for t in mice._purview_ties
                if t is not mice
            )
            if include_peers
            else ()
        )
    return struct_cls(
        ria=to_schema(mice.ria),
        purview_margin=_enc_optional(mice.purview_margin),
        purview_tie_peers=peers,
        purview_tie_member=member,
    )


def _decode_mice(cls: type, struct: Any) -> Any:
    instance = cls(from_schema(struct.ria))
    if struct.purview_tie_peers is None:
        instance._purview_ties = None
    else:
        _wire_tie_peers(
            instance,
            struct.purview_tie_peers,
            from_schema,
            "_purview_ties",
            include_owner=struct.purview_tie_member,
        )
    instance.purview_margin = _dec_optional(struct.purview_margin)
    return instance


def _register_mice() -> None:
    from pyphi.models.mice import MaximallyIrreducibleCause
    from pyphi.models.mice import MaximallyIrreducibleCauseOrEffect
    from pyphi.models.mice import MaximallyIrreducibleEffect

    _ENCODERS[MaximallyIrreducibleCauseOrEffect] = lambda m: _encode_mice(
        m, schema.MICESchema
    )
    _ENCODERS[MaximallyIrreducibleCause] = lambda m: _encode_mice(
        m, schema.MICECauseSchema
    )
    _ENCODERS[MaximallyIrreducibleEffect] = lambda m: _encode_mice(
        m, schema.MICEEffectSchema
    )
    _DECODERS[schema.MICESchema] = lambda s: _decode_mice(
        MaximallyIrreducibleCauseOrEffect, s
    )
    _DECODERS[schema.MICECauseSchema] = lambda s: _decode_mice(
        MaximallyIrreducibleCause, s
    )
    _DECODERS[schema.MICEEffectSchema] = lambda s: _decode_mice(
        MaximallyIrreducibleEffect, s
    )


def _register_distinction() -> None:
    from pyphi.models.distinction import Distinction

    _ENCODERS[Distinction] = lambda d: schema.DistinctionSchema(
        mechanism=_opt_tuple(d.mechanism),
        cause=to_schema(d.cause),
        effect=to_schema(d.effect),
    )
    _DECODERS[schema.DistinctionSchema] = lambda s: Distinction(
        mechanism=_opt_tuple(s.mechanism),
        cause=from_schema(s.cause),
        effect=from_schema(s.effect),
    )


def _register_distinctions() -> None:
    from pyphi.models.distinctions import Distinctions
    from pyphi.models.distinctions import ResolvedDistinctions
    from pyphi.models.distinctions import UnresolvedDistinctions

    def encoder(struct_cls):
        return lambda d: struct_cls(
            concepts=tuple(to_schema(c) for c in d), scope=_enc_optional(d.scope)
        )

    def decoder(domain_cls):
        return lambda s: domain_cls(
            (from_schema(c) for c in s.concepts), scope=_dec_optional(s.scope)
        )

    _ENCODERS[Distinctions] = encoder(schema.DistinctionsSchema)
    _ENCODERS[UnresolvedDistinctions] = encoder(schema.UnresolvedDistinctionsSchema)
    _ENCODERS[ResolvedDistinctions] = lambda d: schema.ResolvedDistinctionsSchema(
        concepts=tuple(to_schema(c) for c in d),
        resolution_method=d.resolution_method,
        scope=_enc_optional(d.scope),
    )
    _DECODERS[schema.DistinctionsSchema] = decoder(Distinctions)
    _DECODERS[schema.UnresolvedDistinctionsSchema] = decoder(UnresolvedDistinctions)
    _DECODERS[schema.ResolvedDistinctionsSchema] = lambda s: ResolvedDistinctions(
        (from_schema(c) for c in s.concepts),
        resolution_method=s.resolution_method,
        scope=_dec_optional(s.scope),
    )


def _register_provenance() -> None:
    from pyphi.provenance import Provenance

    _ENCODERS[Provenance] = lambda p: schema.ProvenanceSchema(
        pyphi_version=p.pyphi_version,
        git_sha=p.git_sha,
        git_dirty=p.git_dirty,
        timestamp=p.timestamp,
        python_version=p.python_version,
        numpy_version=p.numpy_version,
        scipy_version=p.scipy_version,
        platform=p.platform,
        wall_time=p.wall_time,
        seed=p.seed,
        note=p.note,
        estimator=p.estimator,
    )
    _DECODERS[schema.ProvenanceSchema] = lambda s: Provenance(
        **msgspec.structs.asdict(s)
    )


def _register_macro_unit() -> None:
    from pyphi.macro.units import MacroUnit

    def _enc(u: Any) -> Any:
        return schema.MacroUnitSchema(
            constituents=tuple(
                _enc(c) if isinstance(c, MacroUnit) else int(c) for c in u.constituents
            ),
            update_grain=u.update_grain,
            mapping=tuple(u.mapping),
            background_apportionment=tuple(u.background_apportionment),
        )

    def _dec(s: Any) -> Any:
        return MacroUnit(
            constituents=tuple(
                _dec(c) if isinstance(c, schema.MacroUnitSchema) else int(c)
                for c in s.constituents
            ),
            update_grain=s.update_grain,
            mapping=tuple(s.mapping),
            background_apportionment=tuple(s.background_apportionment),
        )

    _ENCODERS[MacroUnit] = _enc
    _DECODERS[schema.MacroUnitSchema] = _dec


def _encode_optional_units(units: Any) -> Any:
    if units is None:
        return None
    return tuple(to_schema(u) for u in units)


def _decode_optional_units(units: Any) -> Any:
    if units is None:
        return None
    return tuple(from_schema(u) for u in units)


def _register_excluded_candidate() -> None:
    from pyphi.models.complex import ExcludedCandidate

    _ENCODERS[ExcludedCandidate] = lambda e: schema.ExcludedCandidateSchema(
        node_indices=tuple(e.node_indices),
        phi=float(e.phi) if e.phi is not None else None,
        units=_encode_optional_units(e.units),
        ii_ceiling=float(e.ii_ceiling) if e.ii_ceiling is not None else None,
        gated=e.gated,
    )
    _DECODERS[schema.ExcludedCandidateSchema] = lambda s: ExcludedCandidate(
        s.node_indices,
        s.phi,
        units=_decode_optional_units(s.units),
        ii_ceiling=s.ii_ceiling,
        gated=s.gated,
    )


def _encode_iit3_sia(sia: Any, *, include_peers: bool) -> Any:
    return schema.IIT3SIASchema(
        phi=_enc_optional(sia.phi),
        distinctions=_enc_optional(sia.distinctions),
        partitioned_distinctions=_enc_optional(sia.partitioned_distinctions),
        partition=_enc_optional(sia.partition),
        node_indices=_opt_tuple(sia.node_indices),
        node_labels=_enc_labels(sia.node_labels),
        current_state=_opt_tuple(sia.current_state),
        tie_peers=_enc_peers(
            sia, sia.ties, _encode_iit3_sia, include_peers=include_peers
        ),
        runner_up=_enc_runner_up(sia.runner_up),
        reasons=_enc_reasons(sia.reasons),
        config=_enc_config(sia.config),
        provenance=_enc_optional(sia.provenance),
    )


def _decode_iit3_sia(struct: Any) -> Any:
    from pyphi.models.sia import IIT3SystemIrreducibilityAnalysis

    instance = IIT3SystemIrreducibilityAnalysis(
        phi=_dec_optional(struct.phi),
        distinctions=_dec_optional(struct.distinctions),
        partitioned_distinctions=_dec_optional(struct.partitioned_distinctions),
        partition=_dec_optional(struct.partition),
        node_indices=_opt_tuple(struct.node_indices),
        node_labels=_dec_labels(struct.node_labels),
        current_state=_opt_tuple(struct.current_state),
        runner_up=_dec_runner_up(struct.runner_up),
        reasons=_dec_reasons(struct.reasons),
        config=_dec_config(struct.config),
        provenance=_dec_optional(struct.provenance),
    )
    if struct.tie_peers:
        _wire_tie_peers(
            instance, struct.tie_peers, _decode_iit3_sia, "_ties", as_list=True
        )
    return instance


def _register_iit3_sia() -> None:
    from pyphi.models.sia import IIT3SystemIrreducibilityAnalysis

    _ENCODERS[IIT3SystemIrreducibilityAnalysis] = lambda s: _encode_iit3_sia(
        s, include_peers=True
    )
    _DECODERS[schema.IIT3SIASchema] = _decode_iit3_sia


def _enc_intrinsic_diff(diff: Any) -> Any:
    if diff is None:
        return None
    return tuple(
        (schema.DirectionSchema(name=k.name), to_schema(v)) for k, v in diff.items()
    )


def _dec_intrinsic_diff(pairs: Any) -> Any:
    if pairs is None:
        return None
    return {from_schema(k): from_schema(v) for k, v in pairs}


def _enc_reasons(reasons: Any) -> Any:
    # A reason is normally a NullResultReason enum, but some fixtures carry it
    # as a bare name string; store the name either way.
    if reasons is None:
        return None
    return tuple(r.name if hasattr(r, "name") else str(r) for r in reasons)


def _dec_reasons(names: Any) -> Any:
    if names is None:
        return None
    from pyphi.models.explanation import NullResultReason

    return [
        NullResultReason[n] if n in NullResultReason.__members__ else n for n in names
    ]


def _enc_runner_up(runner_up: Any) -> Any:
    if runner_up is None:
        return None
    return schema.RunnerUpSchema(
        partition=to_schema(runner_up.partition),
        phi=to_schema(runner_up.phi),
        normalized_phi=(
            None
            if runner_up.normalized_phi is None
            else to_schema(runner_up.normalized_phi)
        ),
        gap=runner_up.gap,
    )


def _dec_runner_up(struct: Any) -> Any:
    if struct is None:
        return None
    from pyphi.models.explanation import RunnerUp

    return RunnerUp(
        partition=from_schema(struct.partition),
        phi=from_schema(struct.phi),
        normalized_phi=(
            None if struct.normalized_phi is None else from_schema(struct.normalized_phi)
        ),
        gap=struct.gap,
    )


def _config_enc_hook(obj: Any) -> Any:
    # The only non-builtin values in the config layers are the FrozenMap
    # parallel-evaluation mappings; store them as plain dicts so they
    # round-trip. Anything else is a lossy encode — fail loudly.
    from collections.abc import Mapping as _Mapping

    if isinstance(obj, _Mapping):
        return dict(obj)
    raise TypeError(
        f"config field of type {type(obj).__name__} cannot be serialized losslessly"
    )


def _enc_config(config: Any) -> Any:
    if config is None:
        return None
    # ConfigSnapshot is a nested frozen-dataclass tree; encode to plain
    # builtins (config-as-Struct is out of scope).
    return msgspec.to_builtins(config, enc_hook=_config_enc_hook)


def _dec_config(data: Any) -> Any:
    """Decode a stored configuration to a ``ConfigSnapshot``.

    Options that a result was saved with and that the configuration no
    longer has are dropped, so the result still loads.
    """
    if data is None:
        return None
    from pyphi.conf.formalism import REMOVED_ACTUAL_CAUSATION_FIELDS
    from pyphi.conf.snapshot import ConfigSnapshot

    formalism = data.get("formalism")
    actual_causation = formalism.get("actual_causation") if formalism else None
    if actual_causation and not REMOVED_ACTUAL_CAUSATION_FIELDS.isdisjoint(
        actual_causation
    ):
        data = {
            **data,
            "formalism": {
                **formalism,
                "actual_causation": {
                    name: value
                    for name, value in actual_causation.items()
                    if name not in REMOVED_ACTUAL_CAUSATION_FIELDS
                },
            },
        }
    # Payloads written by earlier 2.0 builds stored the FrozenMap
    # parallel-evaluation mappings as their repr strings; recover them.
    infra = data.get("infrastructure")
    if infra:
        for key, value in infra.items():
            if (
                isinstance(value, str)
                and value.startswith("FrozenMap(")
                and value.endswith(")")
            ):
                infra[key] = ast.literal_eval(value[len("FrozenMap(") : -1])
    return ConfigSnapshot.from_builtins(data)


def _iit4_sia_struct_cls(sia: Any) -> Any:
    from pyphi.formalism.iit4 import NullSystemIrreducibilityAnalysis

    if isinstance(sia, NullSystemIrreducibilityAnalysis):
        return schema.NullIIT4SIASchema
    return schema.IIT4SIASchema


def _encode_iit4_sia(sia: Any, *, include_peers: bool) -> Any:
    struct_cls = _iit4_sia_struct_cls(sia)
    return struct_cls(
        phi=to_schema(sia.phi),
        partition=to_schema(sia.partition),
        normalized_phi=to_schema(sia.normalized_phi),
        cause=_enc_optional(sia.cause),
        effect=_enc_optional(sia.effect),
        system_state=_enc_optional(sia.system_state),
        current_state=_opt_tuple(sia.current_state),
        node_indices=_opt_tuple(sia.node_indices),
        node_labels=_enc_labels(sia.node_labels),
        intrinsic_differentiation=_enc_intrinsic_diff(sia.intrinsic_differentiation),
        reasons=_enc_reasons(sia.reasons),
        signed_phi=_enc_optional(sia.signed_phi),
        signed_normalized_phi=_enc_optional(sia.signed_normalized_phi),
        specified_state_certified=sia.specified_state_certified,
        partition_score=sia.partition_score,
        config=_enc_config(sia.config),
        provenance=_enc_optional(sia.provenance),
        tie_peers=_enc_peers(
            sia, sia.ties, _encode_iit4_sia, include_peers=include_peers
        ),
        partition_margin=_enc_optional(sia.partition_margin),
        runner_up=_enc_runner_up(sia.runner_up),
    )


def _decode_iit4_sia(struct: Any) -> Any:
    from pyphi.formalism.iit4 import NullSystemIrreducibilityAnalysis
    from pyphi.formalism.iit4 import SystemIrreducibilityAnalysis

    kwargs = {
        "phi": from_schema(struct.phi),
        "partition": from_schema(struct.partition),
        "normalized_phi": from_schema(struct.normalized_phi),
        "cause": _dec_optional(struct.cause),
        "effect": _dec_optional(struct.effect),
        "system_state": _dec_optional(struct.system_state),
        "current_state": _opt_tuple(struct.current_state),
        "node_indices": _opt_tuple(struct.node_indices),
        "node_labels": _dec_labels(struct.node_labels),
        "intrinsic_differentiation": _dec_intrinsic_diff(
            struct.intrinsic_differentiation
        ),
        "reasons": _dec_reasons(struct.reasons),
        "signed_phi": _dec_optional(struct.signed_phi),
        "signed_normalized_phi": _dec_optional(struct.signed_normalized_phi),
        "specified_state_certified": struct.specified_state_certified,
        "partition_score": struct.partition_score,
        "config": _dec_config(struct.config),
        "provenance": _dec_optional(struct.provenance),
        "partition_margin": _dec_optional(struct.partition_margin),
        "runner_up": _dec_runner_up(struct.runner_up),
    }
    if type(struct) is schema.NullIIT4SIASchema:
        instance = object.__new__(NullSystemIrreducibilityAnalysis)
        SystemIrreducibilityAnalysis.__init__(instance, **kwargs)
    else:
        instance = SystemIrreducibilityAnalysis(**kwargs)
    if struct.tie_peers:
        _wire_tie_peers(
            instance,
            struct.tie_peers,
            _decode_iit4_sia,
            SystemIrreducibilityAnalysis.set_ties,
            as_list=True,
        )
    return instance


def _register_iit4_sia() -> None:
    from pyphi.formalism.iit4 import NullSystemIrreducibilityAnalysis
    from pyphi.formalism.iit4 import SystemIrreducibilityAnalysis

    _ENCODERS[SystemIrreducibilityAnalysis] = lambda s: _encode_iit4_sia(
        s, include_peers=True
    )
    _ENCODERS[NullSystemIrreducibilityAnalysis] = lambda s: _encode_iit4_sia(
        s, include_peers=True
    )
    _DECODERS[schema.IIT4SIASchema] = _decode_iit4_sia
    _DECODERS[schema.NullIIT4SIASchema] = _decode_iit4_sia


def _register_relation() -> None:
    from pyphi.relations import Relation

    _ENCODERS[Relation] = lambda r: schema.RelationSchema(
        distinctions=tuple(to_schema(d) for d in r)
    )
    _DECODERS[schema.RelationSchema] = lambda s: Relation(
        [from_schema(d) for d in s.distinctions]
    )


def _register_relations() -> None:
    from pyphi.relations import AnalyticalRelations
    from pyphi.relations import ConcreteRelations
    from pyphi.relations import NullRelations

    _ENCODERS[ConcreteRelations] = lambda rs: schema.ConcreteRelationsSchema(
        relations=tuple(to_schema(r) for r in rs)
    )
    _ENCODERS[NullRelations] = lambda _rs: schema.NullRelationsSchema()
    _ENCODERS[AnalyticalRelations] = lambda rs: schema.AnalyticalRelationsSchema(
        distinctions=to_schema(rs.distinctions)
    )
    _DECODERS[schema.ConcreteRelationsSchema] = lambda s: ConcreteRelations(
        [from_schema(r) for r in s.relations]
    )
    _DECODERS[schema.NullRelationsSchema] = lambda _s: NullRelations()
    _DECODERS[schema.AnalyticalRelationsSchema] = lambda s: AnalyticalRelations(
        from_schema(s.distinctions)
    )


def _relation_indices(relation: Any, table: list, by_id: dict) -> tuple[int, ...]:
    indices = []
    for distinction in relation:
        index = by_id.get(id(distinction))
        if index is None:
            # Fallback to value equality if the relation's distinction is not
            # the identity-shared instance from the CES table.
            index = next((j for j, d in enumerate(table) if d == distinction), None)
            if index is None:
                raise ValueError(
                    "relation references a distinction absent from the CES table"
                )
        indices.append(index)
    return tuple(sorted(indices))


def _encode_relations_ref(relations: Any, table: list, by_id: dict) -> Any:
    from pyphi.relations import AnalyticalRelations
    from pyphi.relations import ConcreteRelations
    from pyphi.relations import NullRelations

    if isinstance(relations, NullRelations):
        return schema.NullRelationsRefSchema()
    if isinstance(relations, AnalyticalRelations):
        return schema.AnalyticalRelationsRefSchema()
    if isinstance(relations, ConcreteRelations):
        refs = tuple(
            schema.RelationRefSchema(
                distinction_indices=_relation_indices(rel, table, by_id)
            )
            for rel in relations
        )
        return schema.ConcreteRelationsRefSchema(relations=refs)
    raise TypeError(f"Cannot normalize relations of type {type(relations).__name__}")


def _decode_relations_ref(
    struct: Any, table: list, distinctions: Any | None = None
) -> Any:
    from pyphi.models.distinctions import ResolvedDistinctions
    from pyphi.relations import AnalyticalRelations
    from pyphi.relations import ConcreteRelations
    from pyphi.relations import NullRelations
    from pyphi.relations import Relation

    if type(struct) is schema.NullRelationsRefSchema:
        return NullRelations()
    if type(struct) is schema.AnalyticalRelationsRefSchema:
        # Reuse the already-decoded distinctions object so the wrapper type
        # and identity are shared with the structure's own distinctions.
        if distinctions is not None:
            return AnalyticalRelations(distinctions)
        return AnalyticalRelations(ResolvedDistinctions(table))
    # Each relation names its distinctions by position in ``table``.
    members_seen: set[frozenset[int]] = set()
    relations = []
    for position, ref in enumerate(struct.relations):
        field = f"relations.relations[{position}].distinction_indices"
        members = _dec_positions(ref.distinction_indices, len(table), field)
        if not members:
            raise ValueError(f"{field} is empty; a relation has at least one relatum")
        if frozenset(members) in members_seen:
            raise ValueError(
                f"{field} repeats an earlier relation among the distinctions at "
                f"{sorted(members)}"
            )
        members_seen.add(frozenset(members))
        relations.append(Relation([table[i] for i in members]))
    return ConcreteRelations(relations)


def _encode_ces(ces: Any, struct_cls: Any) -> Any:
    table = list(ces.distinctions)
    by_id = {id(d): i for i, d in enumerate(table)}
    # Always put the scope on the CES so older readers still label a
    # partial result. A reading method from precomputed input cannot
    # certify the receiving system. Store it separately so older readers
    # see an unknown method and withhold the certificate too.
    distinctions = to_schema(ces.distinctions)
    scope = distinctions.scope or _enc_optional(ces.scope)
    precomputed = None
    if ces._scope_inherited:
        precomputed = schema.PrecomputedReadingsSchema(distinctions.resolution_method)
        distinctions = msgspec.structs.replace(distinctions, resolution_method=None)
    if distinctions.scope is not None:
        distinctions = msgspec.structs.replace(distinctions, scope=None)
    return struct_cls(
        sia=to_schema(ces.sia),
        distinctions=distinctions,
        relations=_encode_relations_ref(ces.relations, table, by_id),
        config=_enc_config(ces.config),
        provenance=_enc_optional(ces.provenance),
        scope=scope,
        precomputed=precomputed,
    )


def _decode_ces(struct: Any, domain_cls: Any) -> Any:
    bag = struct.distinctions
    if struct.precomputed is not None:
        if struct.scope is None or not isinstance(
            bag, schema.ResolvedDistinctionsSchema
        ):
            raise ValueError(
                "precomputed readings require scoped, resolved distinctions"
            )
        if bag.resolution_method is not None:
            raise ValueError("ambiguous reading method for precomputed distinctions")
        bag = msgspec.structs.replace(
            bag, resolution_method=struct.precomputed.resolution_method
        )
    if struct.scope is not None:
        if bag.scope is not None and bag.scope != struct.scope:
            raise ValueError(
                "the structure and its distinctions have conflicting scopes"
            )
        bag = msgspec.structs.replace(bag, scope=struct.scope)
    distinctions = from_schema(bag)
    table = list(distinctions)
    relations = _decode_relations_ref(struct.relations, table, distinctions)
    return domain_cls(
        sia=from_schema(struct.sia),
        distinctions=distinctions,
        relations=relations,
        config=_dec_config(struct.config),
        provenance=_dec_optional(struct.provenance),
        scope=distinctions.scope if struct.precomputed is None else None,
    )


def _register_ces() -> None:
    from pyphi.formalism.iit4 import NullCauseEffectStructure
    from pyphi.models.ces import CauseEffectStructure

    _ENCODERS[CauseEffectStructure] = lambda c: _encode_ces(c, schema.CESSchema)
    _ENCODERS[NullCauseEffectStructure] = lambda c: _encode_ces(c, schema.NullCESSchema)
    _DECODERS[schema.CESSchema] = lambda s: _decode_ces(s, CauseEffectStructure)
    _DECODERS[schema.NullCESSchema] = lambda s: _decode_ces(s, NullCauseEffectStructure)


def _encode_factor(f: Any) -> tuple[bytes, bool]:
    """Encode one conditional factor, storing only the on-probability slice
    of a binary factor whose off slice is its exact float complement.

    The trim is applied only after verifying ``factor[..., 0] == 1.0 −
    factor[..., 1]`` elementwise, so reconstruction on decode is exact; any
    factor failing the check (including every non-binary factor) is stored
    in full.
    """
    arr = np.asarray(f)
    if arr.shape[-1] == 2 and np.array_equal(arr[..., 0], 1.0 - arr[..., 1]):
        return arrays.array_to_bytes(np.ascontiguousarray(arr[..., 1])), True
    return arrays.array_to_bytes(arr), False


def _decode_factor(data: bytes, trimmed: bool) -> np.ndarray:
    arr = arrays.bytes_to_array(data)
    if trimmed:
        return np.stack([1.0 - arr, arr], axis=-1)
    return arr


def _register_substrate() -> None:
    from pyphi.core.tpm.factored import FactoredTPM
    from pyphi.substrate import Substrate

    def _encode_substrate(s: Substrate) -> schema.SubstrateSchema:
        ftpm = s.factored_tpm
        if ftpm.n_nodes >= 64:
            # Full-rank views exceed NumPy's 64-axis limit; store compact
            # parent-indexed tables alongside each unit's parent indices.
            return schema.SubstrateSchema(
                factors=tuple(
                    arrays.array_to_bytes(ftpm.compact_factor(i))
                    for i in range(ftpm.n_nodes)
                ),
                state_space=tuple(tuple(labels) for labels in ftpm.state_space),
                cm=arrays.array_to_bytes(np.asarray(s.cm)),
                node_labels=_enc_labels(s.node_labels),
                parents=tuple(ftpm.parents(i) for i in range(ftpm.n_nodes)),
            )
        encoded = [_encode_factor(f) for f in ftpm.factors]
        return schema.SubstrateSchema(
            factors=tuple(data for data, _ in encoded),
            state_space=tuple(tuple(labels) for labels in ftpm.state_space),
            cm=arrays.array_to_bytes(np.asarray(s.cm)),
            node_labels=_enc_labels(s.node_labels),
            factors_trimmed=tuple(trimmed for _, trimmed in encoded),
        )

    _ENCODERS[Substrate] = _encode_substrate

    def _decode_substrate(s: schema.SubstrateSchema) -> Substrate:
        labels = _dec_labels(s.node_labels)
        label_tuple = None if labels is None else tuple(labels)
        if s.parents is not None:
            factored = FactoredTPM.from_factors(
                factors=tuple(arrays.bytes_to_array(f) for f in s.factors),
                parents=s.parents,
                state_space=s.state_space,
                node_labels=label_tuple,
            )
        else:
            trimmed = s.factors_trimmed or (False,) * len(s.factors)
            factored = FactoredTPM(
                factors=tuple(
                    _decode_factor(f, t) for f, t in zip(s.factors, trimmed, strict=True)
                ),
                state_space=s.state_space,
                # Substrate construction stamps its labels onto the TPM so its
                # repr shows node names; mirror that here (from_factored leaves
                # the TPM's own labels untouched).
                node_labels=label_tuple,
            )
        return Substrate.from_factored(
            factored,
            cm=arrays.bytes_to_array(s.cm),
            node_labels=labels,
        )

    _DECODERS[schema.SubstrateSchema] = _decode_substrate


def _register_system() -> None:
    from pyphi.system import System

    _ENCODERS[System] = lambda s: schema.SystemSchema(
        substrate=to_schema(s.substrate),
        state=tuple(s.state),
        node_indices=tuple(s.node_indices),
        partition=to_schema(s.partition),
        external_indices=tuple(s.external_indices),
        background_conditioning=s.background_conditioning,
        background_state=(
            tuple(s.background_state) if s.background_state is not None else None
        ),
    )
    _DECODERS[schema.SystemSchema] = lambda s: System.from_indices(
        substrate=from_schema(s.substrate),
        state=tuple(s.state),
        subset=tuple(s.node_indices),
        partition=from_schema(s.partition),
        external_indices=tuple(s.external_indices),
        background_conditioning=s.background_conditioning,
        background_state=(
            tuple(s.background_state) if s.background_state is not None else None
        ),
    )


def _ac_state(indices: tuple[int, ...]) -> tuple[int, ...]:
    """Mark stored positions so a replay cannot interpret them as state labels."""
    from pyphi.substrate import _StateIndices

    return _StateIndices(indices)


def _register_transition() -> None:
    from pyphi.actual import Transition

    _ENCODERS[Transition] = lambda t: schema.TransitionSchema(
        substrate=to_schema(t.substrate),
        before_state=tuple(t.before_state),
        after_state=tuple(t.after_state),
        cause_indices=tuple(t.cause_indices),
        effect_indices=tuple(t.effect_indices),
        partition=to_schema(t.partition),
        noise_background=t.noise_background,
    )
    _DECODERS[schema.TransitionSchema] = lambda t: Transition(
        substrate=from_schema(t.substrate),
        before_state=_ac_state(t.before_state),
        after_state=_ac_state(t.after_state),
        cause_indices=tuple(t.cause_indices),
        effect_indices=tuple(t.effect_indices),
        partition=from_schema(t.partition),
        noise_background=t.noise_background,
    )

    from pyphi.actual import TransitionSystem

    _ENCODERS[TransitionSystem] = lambda t: schema.TransitionSystemSchema(
        substrate=to_schema(t.substrate),
        before_state=tuple(t.before_state),
        after_state=tuple(t.after_state),
        cause_indices=tuple(t.cause_indices),
        effect_indices=tuple(t.effect_indices),
        direction=schema.DirectionSchema(name=t.direction.name),
        partition=to_schema(t.partition),
        noise_background=t.noise_background,
    )
    _DECODERS[schema.TransitionSystemSchema] = lambda t: TransitionSystem(
        substrate=from_schema(t.substrate),
        before_state=tuple(t.before_state),
        after_state=tuple(t.after_state),
        cause_indices=tuple(t.cause_indices),
        effect_indices=tuple(t.effect_indices),
        direction=from_schema(t.direction),
        partition=from_schema(t.partition),
        noise_background=t.noise_background,
    )


def _enc_ac_probability(value: Any) -> float | str | None:
    if isinstance(value, Decimal):
        return str(value)
    return None if value is None else float(value)


def _dec_ac_probability(value: float | str | None) -> float | Decimal | None:
    if not isinstance(value, str):
        return value
    try:
        probability = Decimal(value)
    except InvalidOperation as error:
        raise ValueError("Invalid decimal probability in AC analysis") from error
    if not probability.is_finite() or not 0 <= probability <= 1:
        raise ValueError("AC probability must be finite and between 0 and 1")
    return probability


def _encode_ac_ria(ria: Any, *, include_peers: bool) -> Any:
    return schema.AcRIASchema(
        alpha=float(ria.alpha),
        state=tuple(ria.state),
        direction=schema.DirectionSchema(name=ria.direction.name),
        mechanism=tuple(ria.mechanism),
        # A reducible link's null RIA has no purview, partition, or
        # probabilities.
        purview=_opt_tuple(ria.purview),
        partition=_enc_optional(ria.partition),
        probability=_enc_ac_probability(ria.probability),
        partitioned_probability=_enc_ac_probability(ria.partitioned_probability),
        partition_tie_peers=_enc_peers(
            ria, ria._partition_ties, _encode_ac_ria, include_peers=include_peers
        ),
        node_labels=_enc_labels(ria.node_labels),
        reasons=_enc_reasons(ria.reasons),
    )


def _decode_ac_ria(struct: Any) -> Any:
    from pyphi.models.actual_causation import AcRepertoireIrreducibilityAnalysis

    instance = AcRepertoireIrreducibilityAnalysis(
        alpha=struct.alpha,
        state=_ac_state(struct.state),
        direction=from_schema(struct.direction),
        mechanism=tuple(struct.mechanism),
        purview=_opt_tuple(struct.purview),
        partition=_dec_optional(struct.partition),
        probability=_dec_ac_probability(struct.probability),
        partitioned_probability=_dec_ac_probability(struct.partitioned_probability),
        node_labels=_dec_labels(struct.node_labels),
        reasons=_dec_reasons(struct.reasons),
    )
    if struct.partition_tie_peers:
        _wire_tie_peers(
            instance, struct.partition_tie_peers, _decode_ac_ria, "_partition_ties"
        )
    return instance


def _register_ac_ria() -> None:
    from pyphi.models.actual_causation import AcRepertoireIrreducibilityAnalysis

    _ENCODERS[AcRepertoireIrreducibilityAnalysis] = lambda r: _encode_ac_ria(
        r, include_peers=True
    )
    _DECODERS[schema.AcRIASchema] = _decode_ac_ria


def _register_causal_link() -> None:
    from pyphi.models.actual_causation import CausalLink

    def encode(link):
        peers = link.purview_ties or ()
        extended = link.extended_purview
        return schema.CausalLinkSchema(
            ria=_encode_ac_ria(link.ria, include_peers=True),
            extended_purview=(
                None if extended is None else tuple(tuple(p) for p in extended)
            ),
            # The wire list includes the representative for compatibility.
            # Only its partition group is already encoded in the main RIA.
            purview_tie_peers=tuple(
                _encode_ac_ria(p, include_peers=p is not link.ria) for p in peers
            ),
        )

    def decode(struct):
        representative = _decode_ac_ria(struct.ria)
        peers = tuple(
            representative if p.purview == struct.ria.purview else _decode_ac_ria(p)
            for p in struct.purview_tie_peers
        )
        extended = struct.extended_purview
        return CausalLink(
            ria=representative,
            extended_purview=(
                None if extended is None else tuple(tuple(p) for p in extended)
            ),
            purview_ties=peers if peers else None,
        )

    _ENCODERS[CausalLink] = encode
    _DECODERS[schema.CausalLinkSchema] = decode


def _register_account() -> None:
    from pyphi.models.actual_causation import Account
    from pyphi.models.actual_causation import DirectedAccount

    _ENCODERS[Account] = lambda a: schema.AccountSchema(
        causal_links=tuple(to_schema(link) for link in a)
    )
    _ENCODERS[DirectedAccount] = lambda a: schema.DirectedAccountSchema(
        causal_links=tuple(to_schema(link) for link in a)
    )
    _DECODERS[schema.AccountSchema] = lambda s: Account(
        [from_schema(link) for link in s.causal_links]
    )
    _DECODERS[schema.DirectedAccountSchema] = lambda s: DirectedAccount(
        [from_schema(link) for link in s.causal_links]
    )


def _encode_ac_sia(s: Any, *, include_peers: bool, include_nexus: bool = False) -> Any:
    # The nexus and each peer's partition group are separate cycles.
    nexus_peers = None
    if include_nexus and s.nexus_ties is not None:
        nexus_peers = tuple(
            _encode_ac_sia(peer, include_peers=True)
            for peer in s.nexus_ties
            if peer is not s
        )
    return schema.AcSIASchema(
        alpha=None if s.alpha is None else float(s.alpha),
        direction=_enc_optional_direction(s.direction),
        account=_enc_optional(s.account),
        partitioned_account=_enc_optional(s.partitioned_account),
        partition=_enc_optional(s.partition),
        before_state=_opt_tuple(s.before_state),
        after_state=_opt_tuple(s.after_state),
        size=s.size,
        node_indices=_opt_tuple(s.node_indices),
        cause_indices=_opt_tuple(s.cause_indices),
        effect_indices=_opt_tuple(s.effect_indices),
        node_labels=_enc_labels(s.node_labels),
        reasons=_enc_reasons(s.reasons),
        config=_enc_config(s.config),
        provenance=_enc_optional(s.provenance),
        tie_peers=_enc_peers(
            s, s.partition_ties, _encode_ac_sia, include_peers=include_peers
        ),
        nexus_tie_peers=nexus_peers,
    )


def _decode_ac_sia(struct: Any) -> Any:
    from pyphi.models.actual_causation import AcSystemIrreducibilityAnalysis

    instance = AcSystemIrreducibilityAnalysis(
        alpha=struct.alpha,
        direction=_dec_optional(struct.direction),
        account=_dec_optional(struct.account),
        partitioned_account=_dec_optional(struct.partitioned_account),
        partition=_dec_optional(struct.partition),
        before_state=_ac_state(struct.before_state)
        if struct.before_state is not None
        else None,
        after_state=_ac_state(struct.after_state)
        if struct.after_state is not None
        else None,
        size=struct.size,
        node_indices=_opt_tuple(struct.node_indices),
        cause_indices=_opt_tuple(struct.cause_indices),
        effect_indices=_opt_tuple(struct.effect_indices),
        node_labels=_dec_labels(struct.node_labels),
        reasons=_dec_reasons(struct.reasons),
        config=_dec_config(struct.config),
        provenance=_dec_optional(struct.provenance),
    )
    if struct.tie_peers:
        # Older files used one field for both comparisons. A cut never
        # changes the transition's cause or effect domain.
        legacy_nexus = struct.nexus_tie_peers is None and any(
            (peer.cause_indices, peer.effect_indices)
            != (struct.cause_indices, struct.effect_indices)
            for peer in struct.tie_peers
        )
        _wire_tie_peers(
            instance,
            struct.tie_peers,
            _decode_ac_sia,
            "_nexus_ties" if legacy_nexus else "_partition_ties",
        )
    if struct.nexus_tie_peers is not None:
        _wire_tie_peers(instance, struct.nexus_tie_peers, _decode_ac_sia, "_nexus_ties")
    return instance


def _register_ac_sia() -> None:
    from pyphi.models.actual_causation import AcSystemIrreducibilityAnalysis

    _ENCODERS[AcSystemIrreducibilityAnalysis] = lambda s: _encode_ac_sia(
        s, include_peers=True, include_nexus=True
    )
    _DECODERS[schema.AcSIASchema] = _decode_ac_sia


def _enc_optional_direction(direction: Any) -> Any:
    if direction is None:
        return None
    return schema.DirectionSchema(name=direction.name)


def _register_complex() -> None:
    from pyphi.models.complex import Complex

    _ENCODERS[Complex] = lambda c: schema.ComplexSchema(
        sia=to_schema(c.sia),
        substrate=to_schema(c.substrate),
        is_maximal=bool(c.is_maximal),
        excluded=tuple(to_schema(e) for e in c.excluded),
        units=_encode_optional_units(c.units),
        node_indices=tuple(c.node_indices),
    )
    _DECODERS[schema.ComplexSchema] = lambda s: Complex(
        sia=from_schema(s.sia),
        substrate=from_schema(s.substrate),
        is_maximal=s.is_maximal,
        excluded=tuple(from_schema(e) for e in s.excluded),
        units=_decode_optional_units(s.units),
        node_indices=s.node_indices,
    )


def _register_macro_system() -> None:
    from pyphi.core.tpm.factored import FactoredTPM
    from pyphi.macro.system import MacroSystem

    def _encode_macro_system(m: MacroSystem) -> schema.MacroSystemSchema:
        cause = m.macro_cause_marginal
        assert cause is not None
        encoded = [_encode_factor(cause.factor(i)) for i in range(cause.n_nodes)]
        return schema.MacroSystemSchema(
            substrate=to_schema(m.substrate),
            state=tuple(m.state),
            node_indices=tuple(m.node_indices),
            partition=to_schema(m.partition),
            external_indices=tuple(m.external_indices),
            units=tuple(to_schema(u) for u in m.units),
            micro_substrate=to_schema(m.micro_substrate),
            micro_history=tuple(tuple(s) for s in m.micro_history),
            cause_factors=tuple(data for data, _ in encoded),
            cause_factors_trimmed=tuple(trimmed for _, trimmed in encoded),
            cause_state_space=tuple(tuple(labels) for labels in cause.state_space),
            background_conditioning=m.background_conditioning,
            background_state=(
                tuple(m.background_state) if m.background_state is not None else None
            ),
        )

    _ENCODERS[MacroSystem] = _encode_macro_system

    def _decode_macro_system(s: schema.MacroSystemSchema) -> MacroSystem:
        cause = FactoredTPM(
            factors=tuple(
                _decode_factor(f, t)
                for f, t in zip(s.cause_factors, s.cause_factors_trimmed, strict=True)
            ),
            state_space=s.cause_state_space,
        )
        return MacroSystem(
            substrate=from_schema(s.substrate),
            state=tuple(s.state),
            subset=tuple(s.node_indices),
            partition=from_schema(s.partition),
            external_indices=tuple(s.external_indices),
            background_conditioning=s.background_conditioning,
            background_state=(
                tuple(s.background_state) if s.background_state is not None else None
            ),
            units=tuple(from_schema(u) for u in s.units),
            micro_substrate=from_schema(s.micro_substrate),
            micro_history=tuple(tuple(h) for h in s.micro_history),
            macro_cause_marginal=cause,
        )

    _DECODERS[schema.MacroSystemSchema] = _decode_macro_system


def _register_complexes_result() -> None:
    from pyphi.macro.search import ComplexesResult
    from pyphi.macro.search import EvaluationRecord

    _ENCODERS[EvaluationRecord] = lambda r: schema.EvaluationRecordSchema(
        system=to_schema(r.system),
        phi=None if r.phi is None else float(r.phi),
        ii_ceiling=None if r.ii_ceiling is None else float(r.ii_ceiling),
        gated=bool(r.gated),
    )
    _DECODERS[schema.EvaluationRecordSchema] = lambda s: EvaluationRecord(
        system=from_schema(s.system),
        phi=s.phi,
        ii_ceiling=s.ii_ceiling,
        gated=s.gated,
    )

    _ENCODERS[ComplexesResult] = lambda r: schema.ComplexesResultSchema(
        complexes=tuple(to_schema(c) for c in r.complexes),
        records=tuple(to_schema(rec) for rec in r.records),
        ties=tuple(tuple(to_schema(m) for m in clique) for clique in r.ties),
    )
    _DECODERS[schema.ComplexesResultSchema] = lambda s: ComplexesResult(
        complexes=tuple(from_schema(c) for c in s.complexes),
        records=tuple(from_schema(rec) for rec in s.records),
        ties=tuple(tuple(from_schema(m) for m in clique) for clique in s.ties),
    )


def _register_sequences() -> None:
    _ENCODERS[tuple] = lambda t: schema.SequenceSchema(
        items=tuple(to_schema(item) for item in t)
    )
    _ENCODERS[list] = lambda items: schema.SequenceSchema(
        items=tuple(_encode_campaign_value(item) for item in items), is_list=True
    )
    _DECODERS[schema.SequenceSchema] = lambda s: (
        [_decode_campaign_value(item) for item in s.items]
        if s.is_list
        else tuple(from_schema(item) for item in s.items)
    )


def _register_analysis() -> None:
    from pyphi.analysis import Analysis

    _ENCODERS[Analysis] = lambda a: schema.AnalysisSchema(
        system=to_schema(a.system),
        sia=to_schema(a.sia),
        ces=to_schema(a.ces),
    )
    _DECODERS[schema.AnalysisSchema] = _decode_analysis


def _decode_analysis(struct: Any) -> Any:
    from pyphi.analysis import Analysis
    from pyphi.models.ces import CauseEffectStructure
    from pyphi.models.distinctions import ResolvedDistinctions
    from pyphi.relations import NullRelations

    sia = from_schema(struct.sia)
    ces = from_schema(struct.ces)
    if not isinstance(ces, CauseEffectStructure):
        # The 2.0.0 release candidates stored an IIT 3.0 analysis's CES as
        # the bare distinctions.
        ces = CauseEffectStructure(
            sia=sia,
            distinctions=ResolvedDistinctions(ces),
            relations=NullRelations(),
            config=sia.config,
            provenance=sia.provenance,
        )
    return Analysis(system=from_schema(struct.system), sia=sia, ces=ces)


def _register_coverage_report() -> None:
    from pyphi.estimate import CoverageReport

    _ENCODERS[CoverageReport] = lambda c: schema.CoverageReportSchema(
        counts=arrays.array_to_bytes(np.asarray(c.counts)),
        n_units=c.n_units,
        alphabet=(None if all(size == 2 for size in c.alphabet) else tuple(c.alphabet)),
    )
    _DECODERS[schema.CoverageReportSchema] = lambda s: CoverageReport(
        counts=arrays.bytes_to_array(s.counts),
        n_units=s.n_units,
        alphabet=() if s.alphabet is None else tuple(s.alphabet),
    )


def _register_substrate_posterior() -> None:
    from pyphi.estimate import SubstratePosterior

    def encode(p: Any) -> schema.SubstratePosteriorSchema:
        # Binary posteriors keep the two-array form; units with more states
        # are written as one array of Dirichlet parameters per unit.
        binary = p.is_binary
        return schema.SubstratePosteriorSchema(
            alpha_on=(arrays.array_to_bytes(np.asarray(p.alpha_on)) if binary else None),
            alpha_off=(
                arrays.array_to_bytes(np.asarray(p.alpha_off)) if binary else None
            ),
            regime=p.regime,
            prior=float(p.prior),
            coverage=to_schema(p.coverage),
            node_labels=_opt_tuple(p.node_labels),
            provenance=to_schema(p.provenance),
            alpha=(
                None
                if binary
                else tuple(arrays.array_to_bytes(np.asarray(unit)) for unit in p.alpha)
            ),
        )

    def decode(s: schema.SubstratePosteriorSchema) -> Any:
        fields = {
            "regime": s.regime,
            "prior": s.prior,
            "coverage": from_schema(s.coverage),
            "node_labels": _opt_tuple(s.node_labels),
            "provenance": from_schema(s.provenance),
        }
        if s.alpha is not None:
            return SubstratePosterior(
                alpha=[arrays.bytes_to_array(unit) for unit in s.alpha], **fields
            )
        if s.alpha_on is None or s.alpha_off is None:
            raise ValueError(
                "a saved substrate posterior holds either alpha, or alpha_on "
                "and alpha_off; this one holds neither"
            )
        return SubstratePosterior(
            alpha_on=arrays.bytes_to_array(s.alpha_on),
            alpha_off=arrays.bytes_to_array(s.alpha_off),
            **fields,
        )

    _ENCODERS[SubstratePosterior] = encode
    _DECODERS[schema.SubstratePosteriorSchema] = decode


def _register_phi_posterior() -> None:
    from pyphi.estimate import PhiPosterior

    _ENCODERS[PhiPosterior] = lambda p: schema.PhiPosteriorSchema(
        samples=arrays.array_to_bytes(np.asarray(p.samples)),
        complex_samples=tuple(tuple(c) for c in p.complex_samples),
        state=tuple(p.state),
        subset=_opt_tuple(p.subset),
        seed=p.seed,
        regime=p.regime,
        coverage=to_schema(p.coverage),
        provenance=to_schema(p.provenance),
        screen_margin=p.screen_margin,
        screened=p.screened,
        reference_margins=(
            None if p.reference_margins is None else dict(p.reference_margins)
        ),
        complex_phi_samples=(
            None
            if p.complex_phi_samples is None
            else arrays.array_to_bytes(np.asarray(p.complex_phi_samples))
        ),
        reference_complex=_opt_tuple(p.reference_complex),
        mean_margins=None if p.mean_margins is None else dict(p.mean_margins),
        config=_enc_config(p.config),
    )
    _DECODERS[schema.PhiPosteriorSchema] = lambda s: PhiPosterior(
        samples=arrays.bytes_to_array(s.samples),
        complex_samples=tuple(tuple(c) for c in s.complex_samples),
        state=tuple(s.state),
        subset=_opt_tuple(s.subset),
        seed=s.seed,
        regime=s.regime,
        coverage=from_schema(s.coverage),
        provenance=from_schema(s.provenance),
        screen_margin=s.screen_margin,
        screened=s.screened,
        reference_margins=(
            None if s.reference_margins is None else dict(s.reference_margins)
        ),
        complex_phi_samples=(
            None
            if s.complex_phi_samples is None
            else arrays.bytes_to_array(s.complex_phi_samples)
        ),
        reference_complex=_opt_tuple(s.reference_complex),
        mean_margins=None if s.mean_margins is None else dict(s.mean_margins),
        config=_dec_config(s.config),
    )


def _restore_state_column(frame: Any) -> Any:
    """Mark the positional states stored as ordinary tuples in result tables."""
    from pyphi.substrate import _StateIndices

    if len(frame) and "state" in frame:
        frame["state"] = frame["state"].map(_StateIndices)
    return frame


def _register_sweep_result() -> None:
    from pyphi.sweeps import SweepResult
    from pyphi.sweeps import _cell_key
    from pyphi.sweeps import _long_format

    _ENCODERS[SweepResult] = lambda r: schema.SweepResultSchema(
        df=frames.dataframe_to_schema(r.df),
        results=tuple(_encode_campaign_value(obj) for obj in r.results),
        skipped=tuple(
            (label, formalism, tuple(subset), tuple(state))
            for label, formalism, subset, state in r.skipped
        ),
    )

    def _decode_sweep_result(s: schema.SweepResultSchema) -> Any:
        results = [_decode_campaign_value(obj) for obj in s.results]
        frame = _long_format(frames.schema_to_dataframe(s.df), results)
        return SweepResult(
            df=_restore_state_column(frame),
            results=results,
            skipped=[_cell_key(cell) for cell in s.skipped],
        )

    _DECODERS[schema.SweepResultSchema] = _decode_sweep_result


def _register_trajectory_analysis() -> None:
    from types import MappingProxyType

    from pyphi.analysis import TrajectoryAnalysis
    from pyphi.substrate import _StateIndices

    def _encode_item(obj: Any) -> Any:
        if obj is None or isinstance(obj, (bool, int, float, str)):
            return obj
        if isinstance(obj, np.bool_):
            return bool(obj)
        if isinstance(obj, np.integer):
            return int(obj)
        if isinstance(obj, np.floating):
            return float(obj)
        return to_schema(obj)

    def _decode_item(obj: Any) -> Any:
        if obj is None or isinstance(obj, (bool, int, float, str)):
            return obj
        return from_schema(obj)

    def _encode_trajectory(r: TrajectoryAnalysis) -> schema.TrajectoryAnalysisSchema:
        items = list(r.unique_results.items())
        return schema.TrajectoryAnalysisSchema(
            states=tuple(tuple(int(x) for x in s) for s in r.states),
            unique_states=tuple(tuple(int(x) for x in s) for s, _ in items),
            unique_results=tuple(_encode_item(v) for _, v in items),
            skipped=tuple(tuple(int(x) for x in s) for s in r.skipped),
            df=frames.dataframe_to_schema(r._frame),
        )

    def _decode_trajectory(s: schema.TrajectoryAnalysisSchema) -> TrajectoryAnalysis:
        unique: dict[tuple[int, ...], Any] = {
            _StateIndices(state): _decode_item(val)
            for state, val in zip(s.unique_states, s.unique_results, strict=True)
        }
        return TrajectoryAnalysis(
            states=tuple(map(_StateIndices, s.states)),
            unique_results=MappingProxyType(unique),
            skipped=tuple(map(_StateIndices, s.skipped)),
            _frame=_restore_state_column(frames.schema_to_dataframe(s.df)),
        )

    _ENCODERS[TrajectoryAnalysis] = _encode_trajectory
    _DECODERS[schema.TrajectoryAnalysisSchema] = _decode_trajectory


def _register_landscape() -> None:
    from pyphi.landscape import LandscapeSection
    from pyphi.landscape import Perturbation

    _ENCODERS[LandscapeSection] = lambda r: schema.LandscapeSectionSchema(
        df=frames.dataframe_to_schema(r.df),
        sias=tuple(to_schema(sia) for sia in r.sias),
        skipped=tuple(float(theta) for theta in r.skipped),
    )

    def _decode_landscape_section(s: schema.LandscapeSectionSchema) -> Any:
        from pyphi.landscape import _is_rc_part_id
        from pyphi.landscape import _part_id

        df = frames.schema_to_dataframe(s.df)
        sias = [from_schema(sia) for sia in s.sias]
        # Release candidates wrote another partition string; the analyses
        # the rows came from give the current one.
        if "partition" in df.columns and len(sias) == len(df):
            df["partition"] = [
                _part_id(sia.partition) if _is_rc_part_id(value) else value
                for value, sia in zip(df["partition"], sias, strict=True)
            ]
        return LandscapeSection(df=df, sias=sias, skipped=list(s.skipped))

    _DECODERS[schema.LandscapeSectionSchema] = _decode_landscape_section

    def nan_to_none(value: float) -> float | None:
        return None if math.isnan(value) else float(value)

    def none_to_nan(value: float | None) -> float:
        return math.nan if value is None else value

    _ENCODERS[Perturbation] = lambda p: schema.PerturbationSchema(
        theta=float(p.theta),
        h=float(p.h),
        quantity=p.quantity,
        value=nan_to_none(p.value),
        derivative=nan_to_none(p.derivative),
        left_derivative=nan_to_none(p.left_derivative),
        right_derivative=nan_to_none(p.right_derivative),
        margins={k: nan_to_none(v) for k, v in p.margins.items()},
        margin_derivatives={k: nan_to_none(v) for k, v in p.margin_derivatives.items()},
        same_regime=bool(p.same_regime),
        sias=tuple(to_schema(sia) for sia in p.sias),
    )
    _DECODERS[schema.PerturbationSchema] = lambda s: Perturbation(
        theta=s.theta,
        h=s.h,
        quantity=s.quantity,
        value=none_to_nan(s.value),
        derivative=none_to_nan(s.derivative),
        left_derivative=none_to_nan(s.left_derivative),
        right_derivative=none_to_nan(s.right_derivative),
        margins={k: none_to_nan(v) for k, v in s.margins.items()},
        margin_derivatives={k: none_to_nan(v) for k, v in s.margin_derivatives.items()},
        same_regime=s.same_regime,
        sias=tuple(from_schema(sia) for sia in s.sias),
    )


def _encode_campaign_scalar(val: Any) -> Any:
    """Encode a plain scalar, bytes, ndarray, or DataFrame for campaign payloads."""
    val_type = type(val)
    encoded: Any = None
    if val_type is bool or val_type is int or val_type is str:
        encoded = schema.CampaignScalarSchema(value=val)
    elif val_type is float:
        if math.isnan(val):
            encoded = schema.CampaignSpecialFloatSchema(kind="nan")
        elif math.isinf(val):
            sign_kind = "inf" if val > 0 else "-inf"
            encoded = schema.CampaignSpecialFloatSchema(kind=sign_kind)
        else:
            encoded = schema.CampaignScalarSchema(value=val)
    elif val_type is bytes:
        encoded = schema.CampaignBytesSchema(data=val)
    elif val_type is np.ndarray:
        encoded = schema.CampaignArraySchema(data=arrays.array_to_bytes(val))
    elif val_type.__name__ == "DataFrame" and val_type.__module__.startswith("pandas"):
        encoded = frames.dataframe_to_schema(val)
    return encoded


def _encode_campaign_value(val: Any) -> Any:
    """Encode an arbitrary campaign payload (PyPhi object or Python value)."""
    from collections.abc import Mapping

    if val is None:
        return None
    if isinstance(val, np.generic):
        val = val.item()
    scalar = _encode_campaign_scalar(val)
    if scalar is not None:
        return scalar
    val_type = type(val)
    # Check plain containers before _ENCODERS (which maps list/tuple to
    # PyPhi-only CollectionSchema).
    if val_type is tuple:
        return schema.CampaignTupleSchema(
            items=tuple(_encode_campaign_value(x) for x in val)
        )
    if val_type is list:
        return schema.CampaignListSchema(
            items=tuple(_encode_campaign_value(x) for x in val)
        )
    if val_type in _ENCODERS:
        return to_schema(val)
    if isinstance(val, Mapping):
        return schema.CampaignDictSchema(
            items=tuple(
                (_encode_campaign_value(k), _encode_campaign_value(v))
                for k, v in val.items()
            )
        )
    raise TypeError(
        f"cannot serialize value of type {type(val).__name__} in campaign payload; "
        "return a PyPhi result, scalar, ndarray, DataFrame, or container of them"
    )


def _decode_campaign_value(struct: Any) -> Any:
    """Decode an arbitrary campaign payload back to its Python/PyPhi value."""
    if struct is None:
        return None
    return from_schema(struct)


def _register_campaign() -> None:
    from pyphi.campaign.models import MISSING
    from pyphi.campaign.models import CampaignTaskOutput
    from pyphi.campaign.models import CellOutput
    from pyphi.campaign.models import CESShardTask
    from pyphi.campaign.models import MapSharedPayload
    from pyphi.campaign.models import MapTask
    from pyphi.campaign.models import MechanismsShardSpec
    from pyphi.campaign.models import MissingResult
    from pyphi.campaign.models import PartitionStrideShardSpec
    from pyphi.campaign.models import PurviewRangeShardSpec
    from pyphi.campaign.models import RunnerCandidate
    from pyphi.campaign.models import SIAShardSpec
    from pyphi.campaign.models import SIAShardTask
    from pyphi.campaign.models import StrideSummary
    from pyphi.campaign.models import SweepTask
    from pyphi.scope import AxisScope
    from pyphi.scope import CESScope
    from pyphi.substrate import _StateIndices
    from pyphi.sweeps import _cell_key

    # Arbitrary payload wrappers (scalars, arrays, containers, DataFrames).
    _DECODERS[schema.CampaignScalarSchema] = lambda s: s.value
    _DECODERS[schema.CampaignBytesSchema] = lambda s: s.data
    _DECODERS[schema.CampaignSpecialFloatSchema] = lambda s: (
        float("nan")
        if s.kind == "nan"
        else float("inf")
        if s.kind == "inf"
        else float("-inf")
    )
    _DECODERS[schema.CampaignArraySchema] = lambda s: arrays.bytes_to_array(s.data)
    _ENCODERS[MissingResult] = lambda _: schema.CampaignMissingSchema()
    _DECODERS[schema.CampaignMissingSchema] = lambda _: MISSING
    _DECODERS[schema.CampaignTupleSchema] = lambda s: tuple(
        _decode_campaign_value(x) for x in s.items
    )
    _DECODERS[schema.CampaignListSchema] = lambda s: [
        _decode_campaign_value(x) for x in s.items
    ]
    _DECODERS[schema.CampaignDictSchema] = lambda s: {
        _decode_campaign_value(k): _decode_campaign_value(v) for k, v in s.items
    }
    _DECODERS[schema.DataFrameSchema] = frames.schema_to_dataframe

    _ENCODERS[MapSharedPayload] = lambda p: schema.MapSharedPayloadSchema(
        kwargs=schema.CampaignDictSchema(
            items=tuple(
                (_encode_campaign_value(k), _encode_campaign_value(v))
                for k, v in p.kwargs.items()
            )
        )
    )
    _DECODERS[schema.MapSharedPayloadSchema] = lambda s: MapSharedPayload(
        kwargs={
            _decode_campaign_value(k): _decode_campaign_value(v)
            for k, v in s.kwargs.items
        }
    )

    # Stride summaries.
    _ENCODERS[RunnerCandidate] = lambda c: schema.RunnerCandidateSchema(
        index=c.index,
        phi=float(c.phi),
        normalized_phi=float(c.normalized_phi),
        partition=to_schema(c.partition),
    )
    _DECODERS[schema.RunnerCandidateSchema] = lambda s: RunnerCandidate(
        index=s.index,
        phi=s.phi,
        normalized_phi=s.normalized_phi,
        partition=from_schema(s.partition),
    )

    _ENCODERS[StrideSummary] = lambda st: schema.StrideSummarySchema(
        stride=(st.stride[0], st.stride[1]),
        partition_count=st.partition_count,
        evaluated_count=st.evaluated_count,
        tie_indices=tuple(st.tie_indices),
        extra_candidates=tuple(
            (idx, to_schema(cand)) for idx, cand in st.extra_candidates
        ),
        min_scores=tuple((idx, float(score)) for idx, score in st.min_scores),
        all_scores_present=st.all_scores_present,
        stop_index=st.stop_index,
        runner_candidates=tuple(to_schema(rc) for rc in st.runner_candidates),
        scheme=st.scheme,
        pin_key=st.pin_key,
        pair_key=(
            None
            if st.pair_key is None
            else (
                None if st.pair_key[0] is None else tuple(st.pair_key[0]),
                None if st.pair_key[1] is None else tuple(st.pair_key[1]),
            )
        ),
        short_circuit=st.short_circuit,
        whole_sia=st.whole_sia,
        winner_tie_index=st.winner_tie_index,
    )
    _DECODERS[schema.StrideSummarySchema] = lambda s: StrideSummary(
        stride=(s.stride[0], s.stride[1]),
        partition_count=s.partition_count,
        evaluated_count=s.evaluated_count,
        tie_indices=tuple(s.tie_indices),
        extra_candidates=tuple(
            (idx, from_schema(cand)) for idx, cand in s.extra_candidates
        ),
        min_scores=tuple(s.min_scores),
        all_scores_present=s.all_scores_present,
        stop_index=s.stop_index,
        runner_candidates=tuple(from_schema(rc) for rc in s.runner_candidates),
        scheme=s.scheme,
        pin_key=s.pin_key,
        pair_key=s.pair_key,
        short_circuit=s.short_circuit,
        whole_sia=s.whole_sia,
        winner_tie_index=s.winner_tie_index,
    )

    # Tasks & outputs.
    _ENCODERS[SweepTask] = lambda t: schema.CampaignTaskSchema(
        task_id=t.task_id,
        kind=t.kind,
        compute=t.compute,
        compute_ref=t.compute_ref,
        config_overrides=dict(t.config_overrides),
        cells=tuple(
            (label, formalism, tuple(subset), tuple(state))
            for label, formalism, subset, state in t.cells
        ),
        skip_uncomputable=t.skip_uncomputable,
        scope=None if t.scope is None else to_schema(t.scope),
        congruent=t.congruent,
    )

    def _decode_campaign_task(s: schema.CampaignTaskSchema) -> Any:
        return SweepTask(
            task_id=s.task_id,
            kind="sweep_cells",
            compute=s.compute,
            compute_ref=s.compute_ref,
            config_overrides=dict(s.config_overrides),
            cells=tuple(map(_cell_key, s.cells)),
            skip_uncomputable=s.skip_uncomputable,
            scope=None if s.scope is None else from_schema(s.scope),
            congruent=s.congruent,
        )

    _DECODERS[schema.CampaignTaskSchema] = _decode_campaign_task

    _ENCODERS[MapTask] = lambda t: schema.MapTaskSchema(
        task_id=t.task_id,
        kind=t.kind,
        fn_ref=t.fn_ref,
        config_overrides=dict(t.config_overrides),
        item_indices=tuple(t.item_indices),
        items=tuple(_encode_campaign_value(item) for item in t.items),
        has_shared=t.has_shared,
    )
    _DECODERS[schema.MapTaskSchema] = lambda s: MapTask(
        task_id=s.task_id,
        kind="map_items",
        fn_ref=s.fn_ref,
        config_overrides=dict(s.config_overrides),
        item_indices=tuple(s.item_indices),
        items=tuple(_decode_campaign_value(item) for item in s.items),
        has_shared=s.has_shared,
    )

    _ENCODERS[CellOutput] = lambda e: schema.CellOutputSchema(
        status=e.status,
        result=_encode_campaign_value(e.result),
        traceback=e.traceback,
        summary=None if e.summary is None else to_schema(e.summary),
    )

    def _decode_cell_output(s: schema.CellOutputSchema) -> Any:
        return CellOutput(
            status=s.status,  # type: ignore[arg-type]
            result=_decode_campaign_value(s.result),
            traceback=s.traceback,
            summary=None if s.summary is None else from_schema(s.summary),
        )

    _DECODERS[schema.CellOutputSchema] = _decode_cell_output

    _ENCODERS[CampaignTaskOutput] = lambda o: schema.CampaignTaskOutputSchema(
        task_id=o.task_id,
        pyphi_version=o.pyphi_version,
        entries=tuple(to_schema(e) for e in o.entries),
        metrics=o.metrics,
    )

    def _decode_campaign_task_output(s: schema.CampaignTaskOutputSchema) -> Any:
        return CampaignTaskOutput(
            task_id=s.task_id,
            pyphi_version=s.pyphi_version,
            entries=tuple(from_schema(e) for e in s.entries),
            metrics=s.metrics,
        )

    _DECODERS[schema.CampaignTaskOutputSchema] = _decode_campaign_task_output

    # Scopes.
    def _scope_value(value: Any) -> Any:
        # The original campaign scope can contain NumPy indices and labels.
        # Preserve the distinction so each substrate resolves its own scope.
        if isinstance(value, np.generic):
            return value.item()
        if isinstance(value, (tuple, list)):
            return tuple(_scope_value(item) for item in value)
        return value

    _ENCODERS[AxisScope] = lambda a: schema.AxisScopeSchema(
        explicit=_scope_value(a.explicit),
        min_order=_scope_value(a.min_order),
        max_order=_scope_value(a.max_order),
        containing=_scope_value(a.containing),
        within=_scope_value(a.within),
    )

    def _decode_axis_scope(s: schema.AxisScopeSchema) -> Any:
        return AxisScope(
            explicit=None if s.explicit is None else tuple(tuple(e) for e in s.explicit),
            min_order=s.min_order,
            max_order=s.max_order,
            containing=None if s.containing is None else tuple(s.containing),
            within=None if s.within is None else tuple(s.within),
        )

    _DECODERS[schema.AxisScopeSchema] = _decode_axis_scope

    _ENCODERS[CESScope] = lambda c: schema.CESScopeSchema(
        mechanisms=to_schema(c.mechanisms),
        cause_purviews=to_schema(c.cause_purviews),
        effect_purviews=to_schema(c.effect_purviews),
        max_purview_order_by_mechanism_order=_scope_value(
            c.max_purview_order_by_mechanism_order
        ),
    )

    def _decode_ces_scope(s: schema.CESScopeSchema) -> Any:
        return CESScope(
            mechanisms=from_schema(s.mechanisms),
            cause_purviews=from_schema(s.cause_purviews),
            effect_purviews=from_schema(s.effect_purviews),
            max_purview_order_by_mechanism_order=(
                None
                if s.max_purview_order_by_mechanism_order is None
                else tuple((m, p) for m, p in s.max_purview_order_by_mechanism_order)
            ),
        )

    _DECODERS[schema.CESScopeSchema] = _decode_ces_scope

    # Discriminated shard specs.
    _ENCODERS[MechanismsShardSpec] = lambda s: schema.MechanismsShardSpecSchema(
        mechanisms=tuple(tuple(m) for m in s.mechanisms),
        units=float(s.units),
        memory_bytes=int(s.memory_bytes),
    )
    _DECODERS[schema.MechanismsShardSpecSchema] = lambda s: MechanismsShardSpec(
        mechanisms=tuple(tuple(m) for m in s.mechanisms),
        units=s.units,
        memory_bytes=s.memory_bytes,
    )

    _ENCODERS[PurviewRangeShardSpec] = lambda s: schema.PurviewRangeShardSpecSchema(
        mechanism=tuple(s.mechanism),
        direction=s.direction,
        purviews=tuple(tuple(p) for p in s.purviews),
        units=float(s.units),
        memory_bytes=int(s.memory_bytes),
    )
    _DECODERS[schema.PurviewRangeShardSpecSchema] = lambda s: PurviewRangeShardSpec(
        mechanism=tuple(s.mechanism),
        direction=s.direction,
        purviews=tuple(tuple(p) for p in s.purviews),
        units=s.units,
        memory_bytes=s.memory_bytes,
    )

    _ENCODERS[PartitionStrideShardSpec] = (
        lambda s: schema.PartitionStrideShardSpecSchema(
            mechanism=tuple(s.mechanism),
            direction=s.direction,
            purview=tuple(s.purview),
            stride=(s.stride[0], s.stride[1]),
            units=float(s.units),
            memory_bytes=int(s.memory_bytes),
        )
    )
    _DECODERS[schema.PartitionStrideShardSpecSchema] = (
        lambda s: PartitionStrideShardSpec(
            mechanism=tuple(s.mechanism),
            direction=s.direction,
            purview=tuple(s.purview),
            stride=(s.stride[0], s.stride[1]),
            units=s.units,
            memory_bytes=s.memory_bytes,
        )
    )

    _ENCODERS[SIAShardSpec] = lambda s: schema.SIAShardSpecSchema(
        mode=s.mode,
        stride=None if s.stride is None else (s.stride[0], s.stride[1]),
        units=float(s.units),
        memory_bytes=int(s.memory_bytes),
    )
    _DECODERS[schema.SIAShardSpecSchema] = lambda s: SIAShardSpec(
        mode=s.mode,
        stride=None if s.stride is None else (s.stride[0], s.stride[1]),
        units=s.units,
        memory_bytes=s.memory_bytes,
    )

    # Sharded tasks.
    _ENCODERS[CESShardTask] = lambda t: schema.CESShardTaskSchema(
        task_id=t.task_id,
        kind=t.kind,
        substrate_label=t.substrate_label,
        state=tuple(t.state),
        subset=None if t.subset is None else tuple(t.subset),
        scope=to_schema(t.scope),
        config_overrides=dict(t.config_overrides),
        formalism=t.formalism,
        spec=to_schema(t.spec),
        ordering=t.ordering,
    )

    def _decode_ces_shard_task(s: schema.CESShardTaskSchema) -> Any:
        return CESShardTask(
            task_id=s.task_id,
            kind="ces_shard",
            substrate_label=s.substrate_label,
            state=_StateIndices(s.state),
            subset=None if s.subset is None else tuple(s.subset),
            scope=from_schema(s.scope),
            config_overrides=dict(s.config_overrides),
            formalism=s.formalism,
            spec=from_schema(s.spec),
            ordering=s.ordering,
        )

    _DECODERS[schema.CESShardTaskSchema] = _decode_ces_shard_task

    _ENCODERS[SIAShardTask] = lambda t: schema.SIAShardTaskSchema(
        task_id=t.task_id,
        kind=t.kind,
        substrate_label=t.substrate_label,
        state=tuple(t.state),
        subset=None if t.subset is None else tuple(t.subset),
        config_overrides=dict(t.config_overrides),
        formalism=t.formalism,
        mode=t.mode,
        stride=None if t.stride is None else (t.stride[0], t.stride[1]),
    )

    def _decode_sia_shard_task(s: schema.SIAShardTaskSchema) -> Any:
        return SIAShardTask(
            task_id=s.task_id,
            kind="sia_shard",
            substrate_label=s.substrate_label,
            state=_StateIndices(s.state),
            subset=None if s.subset is None else tuple(s.subset),
            config_overrides=dict(s.config_overrides),
            formalism=s.formalism,
            mode=s.mode,  # type: ignore[arg-type]
            stride=None if s.stride is None else (s.stride[0], s.stride[1]),
        )

    _DECODERS[schema.SIAShardTaskSchema] = _decode_sia_shard_task


def _register_optimization_result() -> None:
    from pyphi.optimization import OptimizationResult

    def _encode_optimization_result(r: Any) -> Any:
        best_objective = float(r.best_objective)
        return schema.OptimizationResultSchema(
            best_params=arrays.array_to_bytes(np.asarray(r.best_params, dtype=float)),
            best_objective=None if math.isnan(best_objective) else best_objective,
            best_substrate=to_schema(r.best_substrate),
            best_sia=_enc_optional(r.best_sia),
            trajectory=frames.dataframe_to_schema(r.trajectory),
            bounds=tuple((float(lo), float(hi)) for lo, hi in r.bounds),
            seed=int(r.seed),
            goal=r.goal,
            quantity_name=r.quantity_name,
            settings=dict(r.settings),
            config_snapshot=dict(r.config_snapshot),
            n_evaluations=int(r.n_evaluations),
            n_unreachable=int(r.n_unreachable),
        )

    _ENCODERS[OptimizationResult] = _encode_optimization_result

    def _decode_optimization_result(s: schema.OptimizationResultSchema) -> Any:
        from pyphi.landscape import _upgrade_part_id

        best_substrate = from_schema(s.best_substrate)
        best_sia = _dec_optional(s.best_sia)
        trajectory = frames.schema_to_dataframe(s.trajectory)
        # Release candidates wrote another partition string. Every row
        # analyzed the same units, which the best analysis names.
        if best_sia is not None and "partition" in trajectory.columns:
            trajectory["partition"] = [
                _upgrade_part_id(
                    value, best_sia.node_indices, best_substrate.node_labels
                )
                for value in trajectory["partition"]
            ]
        return OptimizationResult(
            best_params=arrays.bytes_to_array(s.best_params),
            best_objective=math.nan if s.best_objective is None else s.best_objective,
            best_substrate=best_substrate,
            best_sia=best_sia,
            trajectory=trajectory,
            bounds=[(lo, hi) for lo, hi in s.bounds],
            seed=s.seed,
            goal=_renamed(s.goal, s.direction),
            quantity_name=_renamed(s.quantity_name, s.objective_name),
            settings=s.settings,
            config_snapshot=s.config_snapshot,
            n_evaluations=s.n_evaluations,
            n_unreachable=s.n_unreachable,
        )

    _DECODERS[schema.OptimizationResultSchema] = _decode_optimization_result


_REGISTERED = False
_REGISTRATION_LOCK = threading.Lock()


def _ensure_registered() -> None:
    """Populate the encoder/decoder registries on first use.

    Registration imports the domain modules; deferring it to the first
    ``to_schema``/``from_schema`` call keeps ``import pyphi.serialize`` free of
    domain imports (and free of import cycles).

    Registration is atomic to observers: the flag is set only after every
    registration has run, under a lock (double-checked), so a concurrent
    caller never sees a partially populated registry.
    """
    global _REGISTERED  # noqa: PLW0603
    if _REGISTERED:
        return
    with _REGISTRATION_LOCK:
        if _REGISTERED:
            return
        _do_register()
        _REGISTERED = True


def _do_register() -> None:
    _register_direction()
    _register_distance_result()
    _register_node_labels()
    _register_state_specification()
    _register_system_state_specification()
    _register_part()
    _register_null_cut()
    _register_directed_bipartition()
    _register_joint_partition()
    _register_joint_bipartition()
    _register_joint_tripartition()
    _register_directed_joint_partition()
    _register_edge_cut()
    _register_complete_edge_cut()
    _register_directed_set_partition()
    _register_ria()
    _register_mice()
    _register_distinction()
    _register_distinctions()
    _register_provenance()
    _register_macro_unit()
    _register_excluded_candidate()
    _register_iit3_sia()
    _register_iit4_sia()
    _register_relation()
    _register_relations()
    _register_ces()
    _register_substrate()
    _register_system()
    _register_transition()
    _register_ac_ria()
    _register_causal_link()
    _register_account()
    _register_ac_sia()
    _register_complex()
    _register_macro_system()
    _register_complexes_result()
    _register_sequences()
    _register_analysis()
    _register_coverage_report()
    _register_substrate_posterior()
    _register_phi_posterior()
    _register_sweep_result()
    _register_trajectory_analysis()
    _register_landscape()
    _register_campaign()
    _register_optimization_result()
