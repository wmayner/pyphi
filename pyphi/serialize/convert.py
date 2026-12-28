"""Convert PyPhi objects to the form in which files store them, and back.

:func:`to_schema` and :func:`from_schema` convert one object, by means of a
function for each type. The classes that describe the stored form are in
:mod:`pyphi.serialize.schema`. To support another type, write a
``_register_<type>`` function for it and call that from ``_do_register``.
"""

import contextvars
import math
import threading
from collections.abc import Callable
from collections.abc import Iterable
from collections.abc import Iterator
from collections.abc import Mapping
from collections.abc import Sequence
from contextlib import contextmanager
from dataclasses import dataclass
from dataclasses import replace
from decimal import Decimal
from decimal import InvalidOperation
from itertools import chain
from typing import Any

import msgspec
import numpy as np

from pyphi.direction import Direction

from . import _compat
from . import _references
from . import arrays
from . import frames
from . import schema

_ENCODERS: dict[type, Callable[[Any], Any]] = {}  # domain type   -> encode
_DECODERS: dict[type, Callable[[Any], Any]] = {}  # schema Struct  -> decode


def _number(value: float) -> schema.NumberSchema:
    """Convert a number, marking infinities and NaN so that they differ from None."""
    if math.isfinite(value):
        return float(value)
    if math.isnan(value):
        return schema.NonFiniteSchema("nan")
    return schema.NonFiniteSchema("inf" if value > 0 else "-inf")


def _optional_number(value: float | None) -> schema.NumberSchema | None:
    return None if value is None else _number(value)


def _native_scalar(value: Any) -> Any:
    """Convert a NumPy scalar to a Python one if there is an equivalent."""
    if isinstance(value, (np.bool_, np.integer, np.floating, np.str_)):
        return value.item()
    return value


def _state_space(labels: Any) -> schema.StateSpaceSchema:
    """Check that state labels can be saved, and return them as Python values."""
    frame = _ENC_FRAME.get()
    msgpack = frame is not None and frame.format == "msgpack"
    result = []
    for i, alphabet in enumerate(labels):
        values = []
        for j, label in enumerate(alphabet):
            value = _native_scalar(label)
            if type(value) not in (bool, int, str) and not (
                type(value) is float and math.isfinite(value)
            ):
                raise ValueError(
                    f"state_space[{i}][{j}] = {label!r} cannot be saved. "
                    "Use a boolean, integer, finite float or string label."
                )
            if msgpack and type(value) is int and not -(2**63) <= value < 2**64:
                raise ValueError(
                    f"state_space[{i}][{j}] = {label!r} exceeds the MessagePack "
                    "integer range. Use format='json' to preserve it."
                )
            values.append(value)
        result.append(tuple(values))
    return tuple(result)


def to_schema(obj: Any) -> Any:
    """Convert an object to its stored form.

    Parameters
    ----------
    obj : object
        The object.

    Returns
    -------
    msgspec.Struct
        An instance of one of the classes in :mod:`pyphi.serialize.schema`.

    Raises
    ------
    TypeError
        If objects of this type can't be saved.
    NotImplementedError
        If ``obj`` is a part of a cause-effect structure.
    """
    _ensure_registered()
    encode = _ENCODERS.get(type(obj))
    if encode is None and isinstance(obj, np.generic):
        obj = _native_scalar(obj)
        encode = _ENCODERS.get(type(obj))
    if encode is None:
        from pyphi.models.ces import StructureView

        if isinstance(obj, StructureView):
            raise NotImplementedError(obj._not_serializable_message())
        raise TypeError(f"No serializer registered for {type(obj).__name__}")
    return encode(obj)


def from_schema(struct: Any) -> Any:
    """Convert the stored form of an object back to the object.

    Parameters
    ----------
    struct : msgspec.Struct
        An instance of one of the classes in :mod:`pyphi.serialize.schema`.

    Returns
    -------
    object
        The object.
    """
    _ensure_registered()
    decode = _DECODERS.get(type(struct))
    if decode is None:
        raise TypeError(f"No deserializer registered for {type(struct).__name__}")
    return decode(struct)


def _enc_optional(obj: Any) -> Any:
    """Encode a nested domain object that may be ``None``."""
    return to_schema(obj) if obj is not None else None


def _wire_tie_peers(
    owner: Any,
    peer_structs: Iterable[Any],
    decoder: Callable[[Any], Any],
    attach: str,
    *,
    as_list: bool = False,
    include_owner: bool = True,
) -> None:
    """Restore a group of ties from a file that stored it as a list of peers."""
    peers = tuple(decoder(p) for p in peer_structs)
    members = (owner, *peers) if include_owner else peers
    tied: Any = list(members) if as_list else members
    for item in (owner, *peers):
        object.__setattr__(item, attach, tied)


@dataclass(slots=True)
class _Encoding:
    format: str
    labels: Any = None
    label_source: Any = None


@dataclass(slots=True, frozen=True)
class _Decoding:
    labels: Any = None
    version: int | None = None
    format: str | None = None
    derive_normalization: bool = False

    @property
    def legacy_json(self) -> bool:
        """Whether the file may have null in place of an infinity or NaN.

        This is the case for JSON files with format version 1 or 2.
        """
        return self.format == "json" and self.version in (1, 2)


# Outside a document, direct schema conversions keep per-object labels.
_ENC_FRAME: contextvars.ContextVar[_Encoding | None] = contextvars.ContextVar(
    "_ENC_FRAME", default=None
)
_NO_DOCUMENT = _Decoding()
_DEC_FRAME: contextvars.ContextVar[_Decoding] = contextvars.ContextVar(
    "_DEC_FRAME", default=_NO_DOCUMENT
)


def _metadata(values: Any, field: str) -> Any:
    """Return ``values``, or raise if JSON would turn a number in them into null."""
    frame = _ENC_FRAME.get()
    if frame is not None and frame.format == "json":
        _check_json_numbers(values, field)
    return values


def _check_json_numbers(value: Any, path: str) -> None:
    if value is None or type(value) in (str, bool, int):
        return
    if isinstance(value, (float, np.floating)) and not math.isfinite(value):
        raise ValueError(
            f"nonfinite metadata at {path} cannot be saved in JSON. "
            "Use format='msgpack' to preserve it."
        )
    if isinstance(value, dict):
        for key, item in value.items():
            _check_json_numbers(item, f"{path}.{key}")
    elif isinstance(value, (tuple, list, set, frozenset)):
        for index, item in enumerate(value):
            _check_json_numbers(item, f"{path}[{index}]")


def _enc_labels(labels: Any) -> Any:
    """Return the unit labels to store with an object.

    A document stores labels once, for the first object that has any. An object
    with the same labels stores None, and one with other labels stores its own.
    An object without labels stores a marker, so that it isn't given the
    document's labels when it is loaded.
    """
    holder = _ENC_FRAME.get()
    if labels is None:
        return None if holder is None else schema.NoUnitLabelsSchema()
    if holder is not None and labels is holder.label_source:
        return None
    encoded = to_schema(labels)
    if holder is None:
        return encoded
    if holder.labels is None:
        holder.labels = encoded
        holder.label_source = labels
        return None
    if encoded == holder.labels:
        return None
    return encoded


def _dec_labels(stored: Any) -> Any:
    """Return an object's labels: those stored with it, or else the document's.

    The marker for an object without labels gives None.
    """
    if type(stored) in (schema.NoUnitLabelsSchema, schema.NoNodeLabelsSchema):
        return None
    if stored is not None:
        return from_schema(stored)
    return _DEC_FRAME.get().labels


def _dec_labels_of(struct: Any) -> Any:
    """Return an object's labels from its ``unit_labels`` or ``node_labels`` field."""
    return _dec_labels(
        _compat.renamed(struct, "unit_labels", "node_labels", default=None)
    )


def encode_document(obj: Any, *, format: str) -> tuple[Any, Any]:
    """Convert an object to the contents of a document.

    Parameters
    ----------
    obj : object
        The object.
    format : {"json", "msgpack"}
        The format that the document will have.

    Returns
    -------
    tuple
        The object's stored form, and the unit labels for the whole document.
    """
    holder = _Encoding(format)
    token = _ENC_FRAME.set(holder)
    try:
        payload = to_schema(obj)
    finally:
        _ENC_FRAME.reset(token)
    return payload, holder.labels


def decode_document(
    payload: Any,
    frame: Any,
    unit_labels: Any = None,
    *,
    format: str,
    format_version: int,
) -> Any:
    """Convert the contents of a document back to the object.

    Parameters
    ----------
    payload : msgspec.Struct
        The object's stored form.
    frame : UnitLabelsSchema, NodeLabelsSchema, or None
        The unit labels stored for the whole document.
    unit_labels : UnitLabels, optional
        Labels to use instead of ``frame``.
    format : {"json", "msgpack"}
        The format of the document.
    format_version : int
        Its format version.

    Returns
    -------
    object
        The object.
    """
    resolved = unit_labels
    if resolved is None and frame is not None:
        resolved = from_schema(frame)
    token = _DEC_FRAME.set(_Decoding(resolved, format_version, format))
    try:
        return from_schema(payload)
    finally:
        _DEC_FRAME.reset(token)


def _dec_optional(struct: Any) -> Any:
    """Decode a nested schema struct that may be ``None``."""
    return from_schema(struct) if struct is not None else None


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
    covered = _references.positions(chain.from_iterable(decoded), n_units, field)
    if len(covered) != n_units:
        raise ValueError(
            f"{field} covers {len(covered)} of the {n_units} positions it partitions"
        )
    return decoded


def _register_direction() -> None:
    _ENCODERS[Direction] = lambda d: schema.DirectionSchema(name=d.name)
    _DECODERS[schema.DirectionSchema] = lambda s: Direction[s.name]


def _register_scalars() -> None:
    def identity(value: Any) -> Any:
        return value

    for cls in (bool, int, str, float):
        _ENCODERS[cls] = _number if cls is float else identity
        _DECODERS[cls] = identity
    _DECODERS[schema.NonFiniteSchema] = lambda s: float(s.value)


def _register_distance_result() -> None:
    from pyphi.measures.distribution import DistanceResult

    def checked_aux(aux: dict) -> dict:
        # Each key becomes a constructor keyword and a public attribute.
        for key in aux:
            if not key.isidentifier() or key.startswith("_"):
                raise ValueError(
                    f"aux of a distance result has the key {key!r}, which is "
                    "not a public attribute name"
                )
            if key in ("value", "cls") or hasattr(DistanceResult, key):
                raise ValueError(
                    f"aux of a distance result has the key {key!r}, which is "
                    "reserved by the result class"
                )
        return aux

    _ENCODERS[DistanceResult] = lambda r: schema.DistanceResultSchema(
        value=_number(r), aux=_metadata(checked_aux(r._public_aux_data()), "aux")
    )
    _DECODERS[schema.DistanceResultSchema] = lambda s: DistanceResult(
        from_schema(s.value), **checked_aux(s.aux)
    )


def _register_unit_labels() -> None:
    from pyphi.labels import UnitLabels

    _ENCODERS[UnitLabels] = lambda n: schema.UnitLabelsSchema(
        labels=tuple(n.labels), unit_indices=tuple(n.unit_indices)
    )
    _DECODERS[schema.UnitLabelsSchema] = lambda s: UnitLabels(
        s.labels, _compat.renamed(s, "unit_indices", "node_indices")
    )
    _DECODERS[schema.NodeLabelsSchema] = lambda s: UnitLabels(s.labels, s.node_indices)


def _encode_state_spec(spec: Any, owner: Any = None) -> Any:
    # A state family shares two possibly very large arrays. Only share by
    # identity, since a custom peer may carry its own values for either.
    def array(value: Any, name: str) -> bytes | None:
        if owner is not None and value is getattr(owner, name):
            return None
        return arrays.array_to_bytes(np.asarray(value))

    peers: tuple | None = None
    index = 0
    if owner is None and spec.ties:
        # A selected copy can carry the original's family without belonging
        # to it. Preserve that copy's own annotations and arrays.
        index = next((i for i, tie in enumerate(spec.ties) if tie is spec), None)
        peers = tuple(
            _encode_state_spec(t, owner=spec)
            for i, t in enumerate(spec.ties)
            if i != index
        )
    return schema.StateSpecificationSchema(
        direction=schema.DirectionSchema(name=spec.direction.name),
        purview=tuple(spec.purview),
        state=tuple(spec.state),
        intrinsic_specification=to_schema(spec.intrinsic_specification),
        repertoire=array(spec.repertoire, "repertoire"),
        unconstrained_repertoire=array(
            spec.unconstrained_repertoire, "unconstrained_repertoire"
        ),
        tie_peers=peers,
        tie_index=index,
        runner_up_state=_opt_tuple(spec.runner_up_state),
        runner_up_intrinsic_specification=_enc_optional(
            spec.runner_up_intrinsic_specification
        ),
        unit_labels=_enc_labels(spec.unit_labels),
    )


def _decode_state_spec(struct: Any, owner: Any = None) -> Any:
    from pyphi.models.state_specification import StateSpecification

    def array(name: str) -> Any:
        data = getattr(struct, name)
        if data is not None:
            return arrays.bytes_to_array(data)
        if owner is None:
            raise ValueError(f"missing {name} on the state specification")
        return getattr(owner, name)

    instance = StateSpecification(
        direction=from_schema(struct.direction),
        purview=tuple(struct.purview),
        state=tuple(struct.state),
        intrinsic_specification=from_schema(
            _compat.renamed(struct, "intrinsic_specification", "intrinsic_information")
        ),
        repertoire=array("repertoire"),
        unconstrained_repertoire=array("unconstrained_repertoire"),
        runner_up_state=_opt_tuple(struct.runner_up_state),
        runner_up_intrinsic_specification=_dec_optional(
            _compat.renamed(
                struct,
                "runner_up_intrinsic_specification",
                "runner_up_intrinsic_information",
                default=None,
            )
        ),
    )
    instance.unit_labels = _dec_labels_of(struct)
    if owner is None and struct.tie_peers is not None:
        peers = [_decode_state_spec(t, instance) for t in struct.tie_peers]
        if struct.tie_index is not None:
            _references.positions((struct.tie_index,), len(peers) + 1, "tie_index")
            peers.insert(struct.tie_index, instance)
        family = tuple(peers)
        instance.set_ties(family)
        for peer in family:
            peer.set_ties(family)
    elif owner is not None and struct.tie_peers:
        raise ValueError("nested state tie_peers in the same family")
    return instance


def _register_state_specification() -> None:
    from pyphi.models.state_specification import StateSpecification

    _ENCODERS[StateSpecification] = _encode_state_spec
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
        unit_labels=_enc_labels(p.unit_labels),
    )
    _DECODERS[schema.PartSchema] = lambda s: Part(
        tuple(s.mechanism), tuple(s.purview), unit_labels=_dec_labels_of(s)
    )


def _register_null_cut() -> None:
    from pyphi.models.partitions import NullCut

    _ENCODERS[NullCut] = lambda c: schema.NullCutSchema(
        indices=tuple(c.indices), unit_labels=_enc_labels(c.unit_labels)
    )
    _DECODERS[schema.NullCutSchema] = lambda s: NullCut(
        tuple(s.indices), _dec_labels_of(s)
    )


def _register_directed_bipartition() -> None:
    from pyphi.models.partitions import DirectedBipartition

    _ENCODERS[DirectedBipartition] = lambda p: schema.DirectedBipartitionSchema(
        direction=schema.DirectionSchema(name=p.direction.name),
        from_units=tuple(p.from_units),
        to_units=tuple(p.to_units),
        unit_labels=_enc_labels(p.unit_labels),
    )
    _DECODERS[schema.DirectedBipartitionSchema] = lambda s: DirectedBipartition(
        from_schema(s.direction),
        tuple(_compat.renamed(s, "from_units", "from_nodes")),
        tuple(_compat.renamed(s, "to_units", "to_nodes")),
        _dec_labels_of(s),
    )


def _register_joint_partition() -> None:
    from pyphi.models.partitions import JointPartition

    _ENCODERS[JointPartition] = lambda p: schema.JointPartitionSchema(
        parts=tuple(to_schema(part) for part in p.parts),
        unit_labels=_enc_labels(p.unit_labels),
    )
    _DECODERS[schema.JointPartitionSchema] = lambda s: JointPartition(
        *(from_schema(p) for p in s.parts),
        unit_labels=_dec_labels_of(s),
    )


def _register_joint_bipartition() -> None:
    from pyphi.models.partitions import JointBipartition

    _ENCODERS[JointBipartition] = lambda p: schema.JointBipartitionSchema(
        part0=to_schema(p[0]),
        part1=to_schema(p[1]),
        unit_labels=_enc_labels(p.unit_labels),
    )
    _DECODERS[schema.JointBipartitionSchema] = lambda s: JointBipartition(
        from_schema(s.part0),
        from_schema(s.part1),
        unit_labels=_dec_labels_of(s),
    )


def _register_joint_tripartition() -> None:
    from pyphi.models.partitions import JointTripartition

    _ENCODERS[JointTripartition] = lambda p: schema.JointTripartitionSchema(
        parts=tuple(to_schema(part) for part in p.parts),
        unit_labels=_enc_labels(p.unit_labels),
    )
    _DECODERS[schema.JointTripartitionSchema] = lambda s: JointTripartition(
        *(from_schema(p) for p in s.parts),
        unit_labels=_dec_labels_of(s),
    )


def _register_directed_joint_partition() -> None:
    from pyphi.models.partitions import DirectedJointPartition

    _ENCODERS[DirectedJointPartition] = lambda p: schema.DirectedJointPartitionSchema(
        direction=schema.DirectionSchema(name=p.direction.name),
        partition=to_schema(p.partition),
        unit_labels=_enc_labels(p.unit_labels),
    )
    _DECODERS[schema.DirectedJointPartitionSchema] = lambda s: DirectedJointPartition(
        from_schema(s.direction),
        from_schema(s.partition),
        _dec_labels_of(s),
    )


def _register_edge_cut() -> None:
    from pyphi.models.partitions import EdgeCut

    _ENCODERS[EdgeCut] = lambda c: schema.EdgeCutSchema(
        unit_indices=tuple(c.unit_indices),
        cut_matrix=arrays.array_to_bytes(np.asarray(c._cut_matrix)),
        unit_labels=_enc_labels(c.unit_labels),
    )

    def decode(s: schema.EdgeCutSchema) -> EdgeCut:
        unit_indices = _dec_cut_indices(
            _compat.renamed(s, "unit_indices", "node_indices"),
            "unit_indices of an edge cut",
        )
        return EdgeCut(
            unit_indices,
            _dec_cut_matrix(
                s.cut_matrix, len(unit_indices), "cut_matrix of an edge cut"
            ),
            _dec_labels_of(s),
        )

    _DECODERS[schema.EdgeCutSchema] = decode


def _register_complete_edge_cut() -> None:
    from pyphi.models.partitions import TotalCut

    _ENCODERS[TotalCut] = lambda c: schema.TotalCutSchema(
        unit_indices=tuple(c.unit_indices),
        unit_labels=_enc_labels(c.unit_labels),
    )
    _DECODERS[schema.TotalCutSchema] = lambda s: TotalCut(
        _dec_cut_indices(
            _compat.renamed(s, "unit_indices", "node_indices"),
            "unit_indices of a total cut",
        ),
        _dec_labels_of(s),
    )


def _register_directed_set_partition() -> None:
    from pyphi.models.partitions import DirectedSetPartition

    _ENCODERS[DirectedSetPartition] = lambda c: schema.DirectedSetPartitionSchema(
        unit_indices=tuple(c.unit_indices),
        cut_matrix=arrays.array_to_bytes(np.asarray(c._cut_matrix)),
        set_partition=tuple(tuple(part) for part in c.set_partition),
        unit_labels=_enc_labels(c.unit_labels),
    )

    def decode(s: schema.DirectedSetPartitionSchema) -> DirectedSetPartition:
        kind = "a directed set partition"
        unit_indices = _dec_cut_indices(
            _compat.renamed(s, "unit_indices", "node_indices"),
            f"unit_indices of {kind}",
        )
        n_units = len(unit_indices)
        return DirectedSetPartition(
            unit_indices=unit_indices,
            cut_matrix=_dec_cut_matrix(s.cut_matrix, n_units, f"cut_matrix of {kind}"),
            # The blocks hold positions into ``unit_indices``.
            set_partition=_dec_set_partition(
                s.set_partition, n_units, f"set_partition of {kind}"
            ),
            unit_labels=_dec_labels_of(s),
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


def _enc_symbolic_partition_ties(
    ria: Any,
) -> schema.SymbolicPartitionTiesSchema | None:
    from pyphi.models._lazy_ties import AllJointPartitionsFamily
    from pyphi.models._lazy_ties import ComponentPreservingFamily
    from pyphi.models._lazy_ties import PartitionTieSequence

    ties = ria._partition_ties
    if not isinstance(ties, PartitionTieSequence) or ria is not ties.winner:
        return None
    family = ties.partitions
    if isinstance(family, AllJointPartitionsFamily):
        return schema.AllJointPartitionsTiesSchema(zero_loss=ties.zero_loss)
    if isinstance(family, ComponentPreservingFamily):
        return schema.ComponentPreservingTiesSchema(
            components=family.components, zero_loss=ties.zero_loss
        )
    raise TypeError(
        f"No serializer registered for symbolic partition family {type(family).__name__}"
    )


def _decode_partition_families(nodes: list[Any], rows: Sequence[Any]) -> None:
    """Restore the sets of tied partitions that are stored as rules."""
    from pyphi.models._lazy_ties import AllJointPartitionsFamily
    from pyphi.models._lazy_ties import ComponentPreservingFamily
    from pyphi.models._lazy_ties import PartitionTieSequence

    legacy = []
    for node, row in zip(nodes, rows, strict=True):
        stored = row.symbolic_partition_ties
        if stored is None:
            continue
        if isinstance(stored, schema.AllJointPartitionsTiesSchema):
            family: Any = AllJointPartitionsFamily(
                node.mechanism, node.purview, unit_labels=node.unit_labels
            )
        elif isinstance(stored, schema.ComponentPreservingTiesSchema):
            family = ComponentPreservingFamily(
                node.mechanism,
                node.purview,
                stored.components,
                unit_labels=node.unit_labels,
            )
        else:
            raise TypeError(f"unknown partition family {type(stored).__name__}")
        if not family.size:
            raise ValueError("empty symbolic partition family")
        if node.partition != family.unrank(0):
            if _DEC_FRAME.get().version == 4 and node.partition in family:
                legacy.append((node, stored))
                continue
            raise ValueError("symbolic partition descriptor requires its winning row")
        node._partition_ties = PartitionTieSequence(
            node, family, zero_loss=stored.zero_loss
        )

    # The provisional format 4 writer repeated the descriptor on peers.
    # The winning state can follow its peer in the table.
    for peer, stored in legacy:
        for owner, row in zip(nodes, rows, strict=True):
            if (
                isinstance(owner._partition_ties, PartitionTieSequence)
                and owner._partition_ties.winner is owner
                and row.symbolic_partition_ties == stored
                and owner == peer
            ):
                peer._partition_ties = owner._partition_ties
                break
        else:
            raise ValueError("missing symbolic partition owner")


def _encode_ria_row(
    ria: Any, reference: schema.SpecifiedStateRefSchema | None = None
) -> schema.RIASchema:
    return schema.RIASchema(
        phi=to_schema(ria.phi),
        precision=ria.precision,
        direction=schema.DirectionSchema(name=ria.direction.name),
        mechanism=tuple(ria.mechanism),
        mechanism_state=_opt_tuple(ria.mechanism_state),
        purview=tuple(ria.purview),
        current_state=_opt_tuple(ria.current_state),
        partition=to_schema(ria.partition),
        repertoire=_enc_array(ria.repertoire),
        partitioned_repertoire=_enc_array(ria.partitioned_repertoire),
        specified_state=reference or _enc_optional(ria.specified_state),
        unit_labels=_enc_labels(ria.unit_labels),
        symbolic_partition_ties=_enc_symbolic_partition_ties(ria),
        partition_margin=_enc_optional(ria.partition_margin),
        signed_phi=_enc_optional(ria.signed_phi),
        selectivity=_optional_number(ria.selectivity),
        reasons=_enc_reasons(ria.reasons),
        signed_normalized_phi=_optional_number(ria.signed_normalized_phi),
    )


def _decode_ria_row(struct: Any, earlier: list[Any]) -> Any:
    from pyphi.models.ria import RepertoireIrreducibilityAnalysis

    spec = struct.specified_state
    instance = RepertoireIrreducibilityAnalysis(
        phi=from_schema(struct.phi),
        direction=from_schema(struct.direction),
        mechanism=tuple(struct.mechanism),
        purview=tuple(struct.purview),
        partition=from_schema(struct.partition),
        repertoire=_dec_array(struct.repertoire),
        partitioned_repertoire=_dec_array(struct.partitioned_repertoire),
        specified_state=(
            _references.state(spec, earlier)
            if isinstance(spec, schema.SpecifiedStateRefSchema)
            else _dec_optional(spec)
        ),
        mechanism_state=_opt_tuple(struct.mechanism_state),
        current_state=_opt_tuple(
            _compat.renamed(struct, "current_state", "purview_state", default=None)
        ),
        unit_labels=_dec_labels_of(struct),
        partition_margin=_dec_optional(struct.partition_margin),
        signed_phi=_dec_optional(struct.signed_phi),
        signed_normalized_phi=_dec_optional(struct.signed_normalized_phi),
        precision=struct.precision,
        _derive_normalization=_DEC_FRAME.get().derive_normalization,
        selectivity=_dec_optional(struct.selectivity),
        reasons=_dec_reasons(struct.reasons),
    )
    return instance


def _singleton(ties: Any, owner: Any, kind: type = tuple) -> bool:
    return isinstance(ties, kind) and len(ties) == 1 and ties[0] is owner


def _encode_rias(roots: list[Any]) -> tuple[Any, dict[int, int]]:
    """Convert analyses and all the analyses that they refer to, in one table."""
    from pyphi.models._lazy_ties import PartitionTieSequence

    first = roots[0]
    if (
        len(roots) == 1
        and (first._state_ties is None or _singleton(first._state_ties, first))
        and (
            first._partition_ties is None
            or _singleton(first._partition_ties, first)
            or (
                isinstance(first._partition_ties, PartitionTieSequence)
                and first._partition_ties.winner is first
            )
        )
    ):
        return _encode_ria_row(first), {id(first): 0}

    table = _references.TieTable(roots)
    links = table.links(_references.RIA_FIELDS)
    states = _references.StateReferences()
    rows = [
        _encode_ria_row(ria, states.reference(ria.specified_state, i))
        for i, ria in enumerate(table.nodes)
    ]
    ties = table.pack(rows[1:], links)
    return msgspec.structs.replace(rows[0], ties=ties), table.indices


def _decode_rias(struct: Any) -> list[Any]:
    """Create all the analyses of a table, then restore the ties among them."""
    ties = struct.ties
    if ties is None:
        instance = _decode_ria_row(struct, [])
        if struct.symbolic_partition_ties is not None:
            _decode_partition_families([instance], [struct])
        # v1 and v2 encoded only the owner's immediate peers.
        if struct.partition_tie_peers:
            _wire_tie_peers(
                instance, struct.partition_tie_peers, from_schema, "_partition_ties"
            )
        if struct.state_tie_peers:
            _wire_tie_peers(instance, struct.state_tie_peers, from_schema, "_state_ties")
        return [instance]

    nodes: list[Any] = []
    rows = (struct, *ties.peers)
    for row in rows:
        if (
            (nodes and row.ties is not None)
            or row.partition_tie_peers
            or row.state_tie_peers
        ):
            raise ValueError("conflicting or nested RIA tie tables")
        nodes.append(_decode_ria_row(row, nodes))
    _decode_partition_families(nodes, rows)
    _references.attach_ties(nodes, ties, _references.RIA_FIELDS)
    return nodes


def _register_ria() -> None:
    from pyphi.models.ria import RepertoireIrreducibilityAnalysis

    _ENCODERS[RepertoireIrreducibilityAnalysis] = lambda r: _encode_rias([r])[0]
    _DECODERS[schema.RIASchema] = lambda s: _decode_rias(s)[0]


def _register_mice() -> None:
    from pyphi.models.mice import MaximallyIrreducibleCause
    from pyphi.models.mice import MaximallyIrreducibleCauseOrEffect
    from pyphi.models.mice import MaximallyIrreducibleEffect

    structs = {
        MaximallyIrreducibleCauseOrEffect: schema.MICESchema,
        MaximallyIrreducibleCause: schema.MICECauseSchema,
        MaximallyIrreducibleEffect: schema.MICEEffectSchema,
    }
    classes = {struct: cls for cls, struct in structs.items()}

    # A unique optimum has three materialized groups of one. Reuse the
    # exact table the general traversal would build for every such MICE.
    singletons = schema.TieTableSchema(
        peers=(), groups=((0,), (0,), (0,)), links=((0, 1, 2),)
    )

    def encode(mice: Any) -> Any:
        kind = structs[type(mice)]
        margin = _enc_optional(mice.purview_margin)
        if (
            _singleton(mice._state_ties, mice)
            and _singleton(mice._partition_ties, mice)
            and _singleton(mice._purview_ties, mice)
        ):
            return kind(ria=to_schema(mice.ria), purview_margin=margin, ties=singletons)
        if (
            mice._state_ties is None
            and mice._partition_ties is None
            and (mice._purview_ties is None or _singleton(mice._purview_ties, mice))
        ):
            return kind(
                ria=to_schema(mice.ria),
                purview_margin=margin,
                purview_tie_peers=None if mice._purview_ties is None else (),
            )

        # Different wrappers can share the same RIA and still have different
        # annotations or purview groups. Keep the two tables independent.
        table = _references.TieTable([mice])
        links = table.links(_references.MICE_FIELDS)
        ria, indices = _encode_rias([m.ria for m in table.nodes])
        peers = tuple(
            structs[type(m)](
                ria=indices[id(m.ria)], purview_margin=_enc_optional(m.purview_margin)
            )
            for m in table.nodes[1:]
        )
        ties = table.pack(peers, links)
        return kind(ria=ria, purview_margin=margin, ties=ties)

    def wrap(row: Any, ria: Any) -> Any:
        obj = classes[type(row)](ria)
        obj.purview_margin = _dec_optional(row.purview_margin)
        return obj

    def decode(struct: Any) -> Any:
        if not isinstance(struct.ria, schema.RIASchema):
            raise ValueError("a standalone MICE needs a full RIA")
        rias = _decode_rias(struct.ria)
        instance = wrap(struct, rias[0])
        if struct.ties is None:
            if struct.purview_tie_peers is not None:
                _wire_tie_peers(
                    instance,
                    struct.purview_tie_peers,
                    from_schema,
                    "_purview_ties",
                    include_owner=struct.purview_tie_member,
                )
            return instance

        if struct.purview_tie_peers is not None or not struct.purview_tie_member:
            raise ValueError("conflicting MICE tie fields")
        if struct.ties == singletons:
            for field in _references.MICE_FIELDS:
                setattr(instance, field, (instance,))
            return instance
        nodes = [instance]
        for peer in struct.ties.peers:
            if (
                peer.ties is not None
                or peer.purview_tie_peers is not None
                or not peer.purview_tie_member
            ):
                raise ValueError("nested MICE tie fields")
            ria = _references.at(rias, peer.ria, "ties.peers.ria")
            nodes.append(wrap(peer, ria))
        _references.attach_ties(nodes, struct.ties, _references.MICE_FIELDS)
        return instance

    for cls, struct in structs.items():
        _ENCODERS[cls] = encode
        _DECODERS[struct] = decode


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


def _encode_distinctions(bag: Any, parent: Any = None) -> Any:
    """Convert distinctions, leaving out settings that the enclosing result also has."""
    from pyphi.models.distinctions import ResolvedDistinctions
    from pyphi.models.distinctions import UnresolvedDistinctions

    if bag is None:
        return None
    fields = {
        "concepts": tuple(to_schema(c) for c in bag),
        "scope": _enc_optional(bag.scope),
        "resolution_state": bag.resolution_state,
        "system_fingerprint": bag.system_fingerprint,
        "config": "parent"
        if parent is not None and bag.config == parent
        else _enc_config(bag.config),
    }
    if isinstance(bag, ResolvedDistinctions):
        return schema.ResolvedDistinctionsSchema(
            **fields,
            resolution_method=bag.resolution_method,
            composition=bag.composition,
        )
    if isinstance(bag, UnresolvedDistinctions):
        return schema.UnresolvedDistinctionsSchema(**fields)
    return schema.DistinctionsSchema(**fields)


def _decode_distinctions(row: Any, parent: Any = msgspec.UNSET) -> Any:
    from pyphi.models.distinctions import Distinctions
    from pyphi.models.distinctions import ResolvedDistinctions
    from pyphi.models.distinctions import UnresolvedDistinctions

    if row is None:
        return None
    if row.config == "parent":
        if parent is msgspec.UNSET:
            raise ValueError("distinctions refer to an absent enclosing result")
        snapshot = parent
    else:
        snapshot = _compat.config_snapshot(row.config)
    items = (from_schema(c) for c in row.concepts)
    fields = {
        "scope": _dec_optional(row.scope),
        "config": snapshot,
        "resolution_state": row.resolution_state,
        "system_fingerprint": row.system_fingerprint,
    }
    if isinstance(row, schema.ResolvedDistinctionsSchema):
        return ResolvedDistinctions(
            items,
            resolution_method=row.resolution_method,
            composition=row.composition,
            **fields,
        )
    cls = (
        UnresolvedDistinctions
        if isinstance(row, schema.UnresolvedDistinctionsSchema)
        else Distinctions
    )
    return cls(items, **fields)


def _register_distinctions() -> None:
    from pyphi.models.distinctions import Distinctions
    from pyphi.models.distinctions import ResolvedDistinctions
    from pyphi.models.distinctions import UnresolvedDistinctions

    for domain, struct in (
        (Distinctions, schema.DistinctionsSchema),
        (UnresolvedDistinctions, schema.UnresolvedDistinctionsSchema),
        (ResolvedDistinctions, schema.ResolvedDistinctionsSchema),
    ):
        _ENCODERS[domain] = _encode_distinctions
        _DECODERS[struct] = _decode_distinctions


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
        wall_time=_optional_number(p.wall_time),
        seed=p.seed,
        note=p.note,
        estimator=None
        if p.estimator is None
        else _metadata(dict(p.estimator), "estimator"),
    )
    _DECODERS[schema.ProvenanceSchema] = lambda s: Provenance(
        **(msgspec.structs.asdict(s) | {"wall_time": _dec_optional(s.wall_time)})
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
        unit_indices=tuple(e.unit_indices),
        phi=_optional_number(e.phi),
        macro_units=_encode_optional_units(e.macro_units),
        ii_ceiling=_optional_number(e.ii_ceiling),
        gated=e.gated,
    )
    _DECODERS[schema.ExcludedCandidateSchema] = lambda s: ExcludedCandidate(
        _compat.renamed(s, "unit_indices", "node_indices"),
        _dec_optional(s.phi),
        macro_units=_decode_optional_units(
            _compat.renamed(s, "macro_units", "units", default=None)
        ),
        ii_ceiling=_dec_optional(s.ii_ceiling),
        gated=s.gated,
    )


def _encode_tied_rows(
    roots: list[Any], fields: tuple[str, ...], encode: Callable[[Any], Any]
) -> tuple[Any, dict[int, int]]:
    """Convert results and all the results tied with them, in one table."""
    row = encode(roots[0])
    table = _references.TieTable(roots)
    links = table.links(fields)
    if table.groups or len(table.nodes) > 1:
        peers = (encode(node) for node in table.nodes[1:])
        row = msgspec.structs.replace(row, ties=table.pack(peers, links))
    return row, table.indices


def _decode_tied_rows(
    struct: Any, fields: tuple[str, ...], decode: Callable[[Any], Any]
) -> list[Any]:
    """Create all the results of a table, then restore the ties among them."""
    if struct.ties is None:
        return [decode(struct)]
    nodes = []
    for row in (struct, *struct.ties.peers):
        if (
            (nodes and row.ties is not None)
            or getattr(row, "tie_peers", ())
            or getattr(row, "partition_tie_peers", ())
            or getattr(row, "nexus_tie_peers", None) is not None
        ):
            raise ValueError("conflicting or nested tie tables")
        nodes.append(decode(row))
    _references.attach_ties(nodes, struct.ties, fields)
    return nodes


def _register_sia(
    cls: type, struct: type, encode_row: Callable, decode_row: Callable
) -> None:
    def encode(sia: Any) -> Any:
        if _singleton(sia.ties, sia, list):
            return encode_row(sia)
        return _encode_tied_rows([sia], ("ties",), encode_row)[0]

    def decode(s: Any) -> Any:
        instance = _decode_tied_rows(s, ("_ties",), decode_row)[0]
        if s.tie_peers:
            _wire_tie_peers(instance, s.tie_peers, from_schema, "_ties", as_list=True)
        return instance

    _ENCODERS[cls] = encode
    _DECODERS[struct] = decode


def _encode_iit3_sia(sia: Any) -> Any:
    return schema.IIT3SIASchema(
        phi=_enc_optional(sia.phi),
        distinctions=_encode_distinctions(sia.distinctions, sia.config),
        partitioned_distinctions=_encode_distinctions(
            sia.partitioned_distinctions, sia.config
        ),
        partition=_enc_optional(sia.partition),
        unit_indices=_opt_tuple(sia.unit_indices),
        unit_labels=_enc_labels(sia.unit_labels),
        current_state=_opt_tuple(sia.current_state),
        system_fingerprint=sia.system_fingerprint,
        search_domain=sia.search_domain,
        runner_up=_enc_runner_up(sia.runner_up),
        reasons=_enc_reasons(sia.reasons),
        config=_enc_config(sia.config),
        provenance=_enc_optional(sia.provenance),
    )


def _decode_iit3_sia(struct: Any) -> Any:
    from pyphi.models.sia import IIT3SystemIrreducibilityAnalysis

    snapshot = _compat.config_snapshot(struct.config)
    with _restoring(snapshot, struct.config):
        distinctions = _decode_distinctions(struct.distinctions, snapshot)
        partitioned = _decode_distinctions(struct.partitioned_distinctions, snapshot)
    return IIT3SystemIrreducibilityAnalysis(
        phi=_dec_optional(struct.phi),
        distinctions=distinctions,
        partitioned_distinctions=partitioned,
        partition=_dec_optional(struct.partition),
        unit_indices=_opt_tuple(
            _compat.renamed(struct, "unit_indices", "node_indices", default=None)
        ),
        unit_labels=_dec_labels_of(struct),
        current_state=_opt_tuple(struct.current_state),
        system_fingerprint=struct.system_fingerprint,
        search_domain=struct.search_domain,
        runner_up=_dec_runner_up(struct.runner_up),
        reasons=_dec_reasons(struct.reasons),
        config=snapshot,
        provenance=_dec_optional(struct.provenance),
    )


def _register_iit3_sia() -> None:
    from pyphi.models.sia import IIT3SystemIrreducibilityAnalysis

    _register_sia(
        IIT3SystemIrreducibilityAnalysis,
        schema.IIT3SIASchema,
        _encode_iit3_sia,
        _decode_iit3_sia,
    )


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
        gap=_optional_number(runner_up.gap),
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
        gap=_dec_optional(struct.gap),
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
    return _metadata(msgspec.to_builtins(config, enc_hook=_config_enc_hook), "config")


@contextmanager
def _restoring(snapshot: Any, recorded: Any = None) -> Iterator[None]:
    """Apply the scientific settings that a result was computed with, while loading it.

    Settings for how to run a computation, such as input validation, stay as
    they are. An analysis stored without a normalized value uses the
    normalization in these settings.
    """
    if snapshot is None:
        yield
        return
    from pyphi.conf import config

    # ConfigSnapshot supplies defaults for absent settings. A default is
    # insufficient evidence to reconstruct an unrecorded normalized value.
    frame = _DEC_FRAME.get()
    derive = (
        frame.version in (1, 2)
        and recorded is not None
        and "distinction_phi_normalization"
        in recorded.get("formalism", {}).get("iit", {})
    )
    token = _DEC_FRAME.set(replace(frame, derive_normalization=derive))
    try:
        with config._use_snapshot(
            replace(snapshot, infrastructure=config.infrastructure)
        ):
            yield
    finally:
        _DEC_FRAME.reset(token)


def _iit4_sia_struct_cls(sia: Any) -> Any:
    from pyphi.formalism.iit4 import NullSystemIrreducibilityAnalysis

    if isinstance(sia, NullSystemIrreducibilityAnalysis):
        return schema.NullIIT4SIASchema
    return schema.IIT4SIASchema


def _encode_iit4_sia(sia: Any) -> Any:
    struct_cls = _iit4_sia_struct_cls(sia)
    return struct_cls(
        phi=to_schema(sia.phi),
        partition=to_schema(sia.partition),
        normalized_phi=to_schema(sia.normalized_phi),
        cause=_enc_optional(sia.cause),
        effect=_enc_optional(sia.effect),
        system_state=_enc_optional(sia.system_state),
        current_state=_opt_tuple(sia.current_state),
        system_fingerprint=sia.system_fingerprint,
        search_domain=sia.search_domain,
        unit_indices=_opt_tuple(sia.unit_indices),
        unit_labels=_enc_labels(sia.unit_labels),
        intrinsic_differentiation=_enc_intrinsic_diff(sia.intrinsic_differentiation),
        reasons=_enc_reasons(sia.reasons),
        signed_phi=_enc_optional(sia.signed_phi),
        signed_normalized_phi=_enc_optional(sia.signed_normalized_phi),
        specified_state_certified=sia.specified_state_certified,
        state_tie=sia.state_tie,
        partition_score=_optional_number(sia.partition_score),
        pre_specificity_phi=_optional_number(sia.pre_specificity_phi),
        config=_enc_config(sia.config),
        provenance=_enc_optional(sia.provenance),
        partition_margin=_enc_optional(sia.partition_margin),
        runner_up=_enc_runner_up(sia.runner_up),
    )


def _decode_iit4_sia(struct: Any) -> Any:
    from pyphi.formalism.iit4 import NullSystemIrreducibilityAnalysis
    from pyphi.formalism.iit4 import SystemIrreducibilityAnalysis

    snapshot = _compat.config_snapshot(struct.config)
    with _restoring(snapshot, struct.config):
        cause = _dec_optional(struct.cause)
        effect = _dec_optional(struct.effect)
    kwargs = {
        "phi": from_schema(struct.phi),
        "partition": from_schema(struct.partition),
        "normalized_phi": from_schema(struct.normalized_phi),
        "cause": cause,
        "effect": effect,
        "system_state": _dec_optional(struct.system_state),
        "current_state": _opt_tuple(struct.current_state),
        "system_fingerprint": struct.system_fingerprint,
        "search_domain": struct.search_domain,
        "unit_indices": _opt_tuple(
            _compat.renamed(struct, "unit_indices", "node_indices", default=None)
        ),
        "unit_labels": _dec_labels_of(struct),
        "intrinsic_differentiation": _dec_intrinsic_diff(
            struct.intrinsic_differentiation
        ),
        "reasons": _dec_reasons(struct.reasons),
        "signed_phi": _dec_optional(struct.signed_phi),
        "signed_normalized_phi": _dec_optional(struct.signed_normalized_phi),
        "specified_state_certified": struct.specified_state_certified,
        "state_tie": struct.state_tie,
        "partition_score": _dec_optional(struct.partition_score),
        "pre_specificity_phi": _dec_optional(struct.pre_specificity_phi),
        "config": snapshot,
        "provenance": _dec_optional(struct.provenance),
        "partition_margin": _dec_optional(struct.partition_margin),
        "runner_up": _dec_runner_up(struct.runner_up),
    }
    if type(struct) is schema.NullIIT4SIASchema:
        instance = object.__new__(NullSystemIrreducibilityAnalysis)
        SystemIrreducibilityAnalysis.__init__(instance, **kwargs)
    else:
        instance = SystemIrreducibilityAnalysis(**kwargs)
    return instance


def _register_iit4_sia() -> None:
    from pyphi.formalism.iit4 import NullSystemIrreducibilityAnalysis
    from pyphi.formalism.iit4 import SystemIrreducibilityAnalysis

    for cls, struct in (
        (SystemIrreducibilityAnalysis, schema.IIT4SIASchema),
        (NullSystemIrreducibilityAnalysis, schema.NullIIT4SIASchema),
    ):
        _register_sia(cls, struct, _encode_iit4_sia, _decode_iit4_sia)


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

    def encode(rs: ConcreteRelations) -> schema.ConcreteRelationsSchema:
        # Equal distinctions from separate computations can carry different
        # annotations. Deduplicate only the very same object.
        table = list({id(d): d for r in rs for d in r}.values())
        by_id = {id(d): i for i, d in enumerate(table)}
        return schema.ConcreteRelationsSchema(
            relations=_encode_relations_ref(rs, table, by_id),
            distinctions=tuple(to_schema(d) for d in table),
        )

    def decode(s: schema.ConcreteRelationsSchema) -> ConcreteRelations:
        if isinstance(s.relations, tuple) and s.distinctions is None:
            return ConcreteRelations(from_schema(r) for r in s.relations)
        if (
            isinstance(s.relations, schema.ConcreteRelationsRefSchema)
            and s.distinctions is not None
        ):
            return _decode_relations_ref(
                s.relations, [from_schema(d) for d in s.distinctions]
            )
        raise ValueError("concrete relations and their distinction table disagree")

    _ENCODERS[ConcreteRelations] = encode
    _ENCODERS[NullRelations] = lambda _rs: schema.NullRelationsSchema()
    _ENCODERS[AnalyticalRelations] = lambda rs: schema.AnalyticalRelationsSchema(
        distinctions=to_schema(rs.distinctions)
    )
    _DECODERS[schema.ConcreteRelationsSchema] = decode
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
        members = _references.positions(ref.distinction_indices, len(table), field)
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
    distinctions = _encode_distinctions(ces.distinctions, ces.config)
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
    recorded = struct.config
    snapshot = _compat.config_snapshot(recorded)
    if struct.sia.config is None:
        with _restoring(snapshot, recorded):
            sia = from_schema(struct.sia)
    else:
        sia = from_schema(struct.sia)
    if snapshot is None and sia.config is not None:
        # Older structures recorded only the embedded SIA's settings.
        iit3 = isinstance(struct.sia, schema.IIT3SIASchema)
        if iit3 == (sia.config.formalism.iit.version == "IIT_3_0"):
            snapshot = sia.config
            recorded = struct.sia.config
    with _restoring(snapshot, recorded):
        distinctions = _decode_distinctions(bag, snapshot)
        table = list(distinctions)
        relations = _decode_relations_ref(struct.relations, table, distinctions)
    return domain_cls(
        sia=sia,
        distinctions=distinctions,
        relations=relations,
        config=snapshot,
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
    """Convert one unit's TPM, storing only half of it if the rest follows from that.

    This is the case for a binary unit if the probability of OFF equals 1 minus
    that of ON exactly, in floating point. Otherwise the TPM is stored in full.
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
        if ftpm.n_units >= 64:
            # Full-rank views exceed NumPy's 64-axis limit; store compact
            # parent-indexed tables alongside each unit's parent indices.
            return schema.SubstrateSchema(
                factors=tuple(
                    arrays.array_to_bytes(ftpm.compact_factor(i))
                    for i in range(ftpm.n_units)
                ),
                state_space=_state_space(ftpm.state_space),
                cm=arrays.array_to_bytes(np.asarray(s.cm)),
                unit_labels=_enc_labels(s.unit_labels),
                parents=tuple(ftpm.parents(i) for i in range(ftpm.n_units)),
            )
        encoded = [_encode_factor(f) for f in ftpm.factors]
        return schema.SubstrateSchema(
            factors=tuple(data for data, _ in encoded),
            state_space=_state_space(ftpm.state_space),
            cm=arrays.array_to_bytes(np.asarray(s.cm)),
            unit_labels=_enc_labels(s.unit_labels),
            factors_trimmed=tuple(trimmed for _, trimmed in encoded),
        )

    _ENCODERS[Substrate] = _encode_substrate

    def _decode_substrate(s: schema.SubstrateSchema) -> Substrate:
        labels = _dec_labels_of(s)
        label_tuple = None if labels is None else tuple(labels)
        if s.parents is not None:
            factored = FactoredTPM.from_factors(
                factors=tuple(arrays.bytes_to_array(f) for f in s.factors),
                parents=s.parents,
                state_space=s.state_space,
                unit_labels=label_tuple,
            )
        else:
            trimmed = s.factors_trimmed or (False,) * len(s.factors)
            factored = FactoredTPM(
                factors=tuple(
                    _decode_factor(f, t) for f, t in zip(s.factors, trimmed, strict=True)
                ),
                state_space=s.state_space,
                # Substrate construction stamps its labels onto the TPM so its
                # repr shows unit names; mirror that here (from_factored leaves
                # the TPM's own labels untouched).
                unit_labels=label_tuple,
            )
        return Substrate.from_factored(
            factored,
            cm=arrays.bytes_to_array(s.cm),
            unit_labels=labels,
        )

    _DECODERS[schema.SubstrateSchema] = _decode_substrate


def _register_system() -> None:
    from pyphi.system import System

    _ENCODERS[System] = lambda s: schema.SystemSchema(
        substrate=to_schema(s.substrate),
        state=tuple(s.state),
        unit_indices=tuple(s.unit_indices),
        partition=to_schema(s.partition),
        external_indices=tuple(s.external_indices),
        background_conditioning=s.background_conditioning,
        checked_conditioning=getattr(s, "_checked_conditioning", None),
        background_state=(
            tuple(s.background_state) if s.background_state is not None else None
        ),
    )

    def decode(s: schema.SystemSchema) -> System:
        from pyphi.conf import config

        # Unpinned standalone systems have no enclosing analysis snapshot.
        # Recheck their recorded convention for construction only. A later
        # computation revalidates if its active convention differs.
        snapshot = None
        if (
            s.background_conditioning is None
            and s.checked_conditioning is not None
            and s.checked_conditioning != config.formalism.iit.background_conditioning
        ):
            active = config.snapshot()
            iit = replace(
                active.formalism.iit, background_conditioning=s.checked_conditioning
            )
            snapshot = replace(active, formalism=replace(active.formalism, iit=iit))
        with _restoring(snapshot):
            return System.from_indices(
                substrate=from_schema(s.substrate),
                state=s.state,
                subset=_compat.renamed(s, "unit_indices", "node_indices"),
                partition=from_schema(s.partition),
                external_indices=s.external_indices,
                background_conditioning=s.background_conditioning,
                background_state=s.background_state,
            )

    _DECODERS[schema.SystemSchema] = decode


def _ac_state(indices: tuple[int, ...]) -> tuple[int, ...]:
    """Mark a stored state as made of positions, not of state labels."""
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
    if value is None:
        return None
    if isinstance(value, Decimal):
        if not value.is_finite() or not 0 <= value <= 1:
            raise ValueError("AC probability must be finite and between 0 and 1")
        return str(value)
    if not math.isfinite(value):
        raise ValueError("AC probability must be finite")
    return float(value)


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


def _encode_ac_ria(ria: Any) -> Any:
    return schema.AcRIASchema(
        alpha=_number(ria.alpha),
        state=tuple(ria.state),
        direction=schema.DirectionSchema(name=ria.direction.name),
        mechanism=tuple(ria.mechanism),
        # A reducible link's null RIA has no purview, partition, or
        # probabilities.
        purview=_opt_tuple(ria.purview),
        partition=_enc_optional(ria.partition),
        probability=_enc_ac_probability(ria.probability),
        partitioned_probability=_enc_ac_probability(ria.partitioned_probability),
        unit_labels=_enc_labels(ria.unit_labels),
        reasons=_enc_reasons(ria.reasons),
    )


def _decode_ac_ria_row(struct: Any) -> Any:
    from pyphi.models.actual_causation import AcRepertoireIrreducibilityAnalysis

    return AcRepertoireIrreducibilityAnalysis(
        alpha=_dec_optional(struct.alpha),
        state=_ac_state(struct.state),
        direction=from_schema(struct.direction),
        mechanism=tuple(struct.mechanism),
        purview=_opt_tuple(struct.purview),
        partition=_dec_optional(struct.partition),
        probability=_dec_ac_probability(struct.probability),
        partitioned_probability=_dec_ac_probability(struct.partitioned_probability),
        unit_labels=_dec_labels_of(struct),
        reasons=_dec_reasons(struct.reasons),
    )


def _decode_ac_rias(struct: Any) -> list[Any]:
    nodes = _decode_tied_rows(struct, _references.AC_RIA_FIELDS, _decode_ac_ria_row)
    if struct.partition_tie_peers:
        _wire_tie_peers(
            nodes[0], struct.partition_tie_peers, from_schema, "_partition_ties"
        )
    return nodes


def _register_ac_ria() -> None:
    from pyphi.models.actual_causation import AcRepertoireIrreducibilityAnalysis

    _ENCODERS[AcRepertoireIrreducibilityAnalysis] = lambda r: _encode_tied_rows(
        [r], _references.AC_RIA_FIELDS, _encode_ac_ria
    )[0]
    _DECODERS[schema.AcRIASchema] = lambda s: _decode_ac_rias(s)[0]


def _register_causal_link() -> None:
    from pyphi.models.actual_causation import CausalLink

    def encode(link):
        peers = link.purview_ties or ()
        extended = link.extended_purview
        ria, indices = _encode_tied_rows(
            [link.ria, *peers], _references.AC_RIA_FIELDS, _encode_ac_ria
        )
        return schema.CausalLinkSchema(
            ria=ria,
            extended_purview=(
                None if extended is None else tuple(tuple(p) for p in extended)
            ),
            purview_ties=tuple(indices[id(p)] for p in peers) or None,
        )

    def decode(struct):
        rias = _decode_ac_rias(struct.ria)
        representative = rias[0]
        if struct.purview_ties is not None:
            if struct.purview_tie_peers:
                raise ValueError("conflicting causal link purview tie fields")
            positions = _references.positions(
                struct.purview_ties, len(rias), "purview_ties"
            )
            peers = tuple(rias[i] for i in positions)
        else:
            # Earlier files repeated the representative at its purview.
            peers = tuple(
                representative if p.purview == struct.ria.purview else from_schema(p)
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


def _encode_ac_sia(s: Any) -> Any:
    return schema.AcSIASchema(
        alpha=_optional_number(s.alpha),
        direction=_enc_optional_direction(s.direction),
        account=_enc_optional(s.account),
        partitioned_account=_enc_optional(s.partitioned_account),
        partition=_enc_optional(s.partition),
        before_state=_opt_tuple(s.before_state),
        after_state=_opt_tuple(s.after_state),
        size=s.size,
        unit_indices=_opt_tuple(s.unit_indices),
        cause_indices=_opt_tuple(s.cause_indices),
        effect_indices=_opt_tuple(s.effect_indices),
        unit_labels=_enc_labels(s.unit_labels),
        reasons=_enc_reasons(s.reasons),
        config=_enc_config(s.config),
        provenance=_enc_optional(s.provenance),
    )


def _decode_ac_sia_row(struct: Any) -> Any:
    from pyphi.models.actual_causation import AcSystemIrreducibilityAnalysis

    return AcSystemIrreducibilityAnalysis(
        alpha=_dec_optional(struct.alpha),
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
        unit_indices=_opt_tuple(
            _compat.renamed(struct, "unit_indices", "node_indices", default=None)
        ),
        cause_indices=_opt_tuple(struct.cause_indices),
        effect_indices=_opt_tuple(struct.effect_indices),
        unit_labels=_dec_labels_of(struct),
        reasons=_dec_reasons(struct.reasons),
        config=_compat.config_snapshot(struct.config),
        provenance=_dec_optional(struct.provenance),
    )


def _decode_ac_sia(struct: Any) -> Any:
    instance = _decode_tied_rows(struct, _references.AC_SIA_FIELDS, _decode_ac_sia_row)[
        0
    ]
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

    _ENCODERS[AcSystemIrreducibilityAnalysis] = lambda s: _encode_tied_rows(
        [s], _references.AC_SIA_FIELDS, _encode_ac_sia
    )[0]
    _DECODERS[schema.AcSIASchema] = _decode_ac_sia


def _enc_optional_direction(direction: Any) -> Any:
    if direction is None:
        return None
    return schema.DirectionSchema(name=direction.name)


def _register_complex() -> None:
    from pyphi.models.complex import Complex
    from pyphi.models.complex import Complexes

    _ENCODERS[Complex] = lambda c: schema.ComplexSchema(
        sia=to_schema(c.sia),
        substrate=to_schema(c.substrate),
        is_maximal=bool(c.is_maximal),
        excluded=tuple(to_schema(e) for e in c.excluded),
        macro_units=_encode_optional_units(c.macro_units),
        unit_indices=tuple(c.unit_indices),
    )
    _DECODERS[schema.ComplexSchema] = lambda s: Complex(
        sia=from_schema(s.sia),
        substrate=from_schema(s.substrate),
        is_maximal=s.is_maximal,
        excluded=tuple(from_schema(e) for e in s.excluded),
        macro_units=_decode_optional_units(
            _compat.renamed(s, "macro_units", "units", default=None)
        ),
        unit_indices=_compat.renamed(s, "unit_indices", "node_indices", default=None),
    )

    _ENCODERS[Complexes] = lambda cs: schema.ComplexesSchema(
        complexes=tuple(to_schema(c) for c in cs),
        ties=tuple(tuple(to_schema(e) for e in clique) for clique in cs.ties),
    )
    _DECODERS[schema.ComplexesSchema] = lambda s: Complexes(
        (from_schema(c) for c in s.complexes),
        ties=tuple(tuple(from_schema(e) for e in clique) for clique in s.ties),
    )


def _register_macro_system() -> None:
    from pyphi.core.tpm.factored import FactoredTPM
    from pyphi.macro.system import MacroSystem

    def _encode_macro_system(m: MacroSystem) -> schema.MacroSystemSchema:
        cause = m.macro_cause_marginal
        assert cause is not None
        encoded = [_encode_factor(cause.factor(i)) for i in range(cause.n_units)]
        return schema.MacroSystemSchema(
            substrate=to_schema(m.substrate),
            state=tuple(m.state),
            unit_indices=tuple(m.unit_indices),
            partition=to_schema(m.partition),
            external_indices=tuple(m.external_indices),
            macro_units=tuple(to_schema(u) for u in m.macro_units),
            micro_substrate=to_schema(m.micro_substrate),
            micro_history=tuple(tuple(s) for s in m.micro_history),
            cause_factors=tuple(data for data, _ in encoded),
            cause_factors_trimmed=tuple(trimmed for _, trimmed in encoded),
            cause_state_space=_state_space(cause.state_space),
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
        micro = from_schema(s.micro_substrate)
        macro_units = _compat.renamed(s, "macro_units", "units")
        return MacroSystem.from_indices(
            substrate=from_schema(s.substrate),
            state=tuple(s.state),
            subset=tuple(_compat.renamed(s, "unit_indices", "node_indices")),
            partition=from_schema(s.partition),
            external_indices=tuple(s.external_indices),
            background_conditioning=s.background_conditioning,
            background_state=(
                tuple(s.background_state) if s.background_state is not None else None
            ),
            macro_units=tuple(from_schema(u) for u in macro_units),
            micro_substrate=micro,
            micro_history=tuple(micro.state_from_indices(h) for h in s.micro_history),
            macro_cause_marginal=cause,
        )

    _DECODERS[schema.MacroSystemSchema] = _decode_macro_system


def _register_complexes_result() -> None:
    from pyphi.macro.search import ComplexesResult
    from pyphi.macro.search import EvaluationRecord

    _ENCODERS[EvaluationRecord] = lambda r: schema.EvaluationRecordSchema(
        system=to_schema(r.system),
        phi=_optional_number(r.phi),
        ii_ceiling=_optional_number(r.ii_ceiling),
        gated=bool(r.gated),
    )
    _DECODERS[schema.EvaluationRecordSchema] = lambda s: EvaluationRecord(
        system=from_schema(s.system),
        phi=_dec_optional(s.phi),
        ii_ceiling=_dec_optional(s.ii_ceiling),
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


def _encode_result_value(value: Any) -> Any:
    """Convert a value from a list, a sweep or a campaign."""
    if type(value) not in _ENCODERS:
        value = value.item() if isinstance(value, np.bytes_) else _native_scalar(value)
    kind = type(value)
    if value is None or kind in _ENCODERS:
        return _enc_optional(value)
    if kind is bytes:
        return schema.CampaignBytesSchema(data=value)
    if kind is np.ndarray:
        return schema.CampaignArraySchema(data=arrays.array_to_bytes(value))
    if isinstance(value, Mapping):
        return schema.CampaignDictSchema(
            items=tuple(
                (_encode_result_value(k), _encode_result_value(v))
                for k, v in value.items()
            )
        )
    if kind.__name__ == "DataFrame" and kind.__module__.startswith("pandas"):
        return frames.dataframe_to_schema(value)
    raise TypeError(
        f"cannot serialize value of type {kind.__name__} in a result. "
        "Return a PyPhi result, scalar, ndarray, DataFrame, or container of them."
    )


def _register_sequences() -> None:
    def encode(items: list | tuple) -> schema.SequenceSchema:
        return schema.SequenceSchema(
            items=tuple(_encode_result_value(item) for item in items),
            is_list=isinstance(items, list),
        )

    _ENCODERS[tuple] = _ENCODERS[list] = encode
    _DECODERS[schema.SequenceSchema] = lambda s: (
        [_dec_optional(item) for item in s.items]
        if s.is_list
        else tuple(_dec_optional(item) for item in s.items)
    )


def _register_analysis() -> None:
    from pyphi.analysis import Analysis

    def encode(a: Analysis) -> schema.AnalysisSchema:
        system = to_schema(a.system)
        ces = to_schema(a.ces)
        if a.sia is not a.ces.sia:
            sia = _compat.shared_sia(to_schema(a.sia), ces.sia)
            ces = msgspec.structs.replace(ces, sia=sia)
        return schema.AnalysisSchema(system=system, ces=ces)

    _ENCODERS[Analysis] = encode
    _DECODERS[schema.AnalysisSchema] = _decode_analysis


def _decode_analysis(struct: Any) -> Any:
    from pyphi.analysis import Analysis

    ces = from_schema(_compat.analysis_ces(struct, _DEC_FRAME.get().version))
    snapshot = ces.sia.config or ces.config
    system = struct.system
    if snapshot is not None and isinstance(system, schema.SystemSchema):
        # The analysis's settings take precedence over a subsequent use of
        # the same live system under a different convention.
        system = msgspec.structs.replace(system, checked_conditioning=None)
    with _restoring(snapshot):
        return Analysis(system=from_schema(system), sia=ces.sia, ces=ces)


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
            prior=_number(p.prior),
            coverage=to_schema(p.coverage),
            unit_labels=_opt_tuple(p.unit_labels),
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
            "prior": from_schema(s.prior),
            "coverage": from_schema(s.coverage),
            "unit_labels": _opt_tuple(
                _compat.renamed(s, "unit_labels", "node_labels", default=None)
            ),
            "provenance": from_schema(s.provenance),
        }
        alpha = None if s.alpha is msgspec.UNSET else s.alpha
        if alpha is not None:
            return SubstratePosterior(
                alpha=[arrays.bytes_to_array(unit) for unit in alpha], **fields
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
        screen_margin=_optional_number(p.screen_margin),
        screened=p.screened,
        reference_margins=(
            None
            if p.reference_margins is None
            else {k: _optional_number(v) for k, v in p.reference_margins.items()}
        ),
        complex_phi_samples=(
            None
            if p.complex_phi_samples is None
            else arrays.array_to_bytes(np.asarray(p.complex_phi_samples))
        ),
        reference_complex=_opt_tuple(p.reference_complex),
        mean_margins=None
        if p.mean_margins is None
        else {k: _optional_number(v) for k, v in p.mean_margins.items()},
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
        screen_margin=_dec_optional(s.screen_margin),
        screened=s.screened,
        reference_margins=(
            None
            if s.reference_margins is None
            else {k: _dec_optional(v) for k, v in s.reference_margins.items()}
        ),
        complex_phi_samples=(
            None
            if s.complex_phi_samples is None
            else arrays.bytes_to_array(s.complex_phi_samples)
        ),
        reference_complex=_opt_tuple(s.reference_complex),
        mean_margins=None
        if s.mean_margins is None
        else {k: _dec_optional(v) for k, v in s.mean_margins.items()},
        config=_compat.config_snapshot(s.config),
    )


def _restore_state_column(frame: Any) -> Any:
    """Mark the states in a table as made of positions, not of state labels."""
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
        results=tuple(_encode_result_value(obj) for obj in r.results),
        skipped=tuple(
            (label, formalism, tuple(subset), tuple(state))
            for label, formalism, subset, state in r.skipped
        ),
        provenance=_enc_optional(r.provenance),
    )

    def _decode_sweep_result(s: schema.SweepResultSchema) -> Any:
        results = [_dec_optional(obj) for obj in s.results]
        frame = _long_format(frames.schema_to_dataframe(s.df), results)
        context = _DEC_FRAME.get()
        if context.legacy_json:
            _compat.sweep_scalars(
                results, frame, s.results if context.version == 2 else ()
            )
        return SweepResult(
            df=_restore_state_column(frame),
            results=results,
            skipped=[_cell_key(cell) for cell in s.skipped],
            provenance=_dec_optional(s.provenance),
        )

    _DECODERS[schema.SweepResultSchema] = _decode_sweep_result


def _register_trajectory_analysis() -> None:
    from pyphi.analysis import TrajectoryAnalysis
    from pyphi.data_structures.frozen_map import FrozenMap
    from pyphi.substrate import _StateIndices

    def _encode_trajectory(r: TrajectoryAnalysis) -> schema.TrajectoryAnalysisSchema:
        items = list(r.unique_results.items())
        return schema.TrajectoryAnalysisSchema(
            states=tuple(tuple(int(x) for x in s) for s in r.states),
            unique_states=tuple(tuple(int(x) for x in s) for s, _ in items),
            unique_results=tuple(_encode_result_value(v) for _, v in items),
            skipped=tuple(tuple(int(x) for x in s) for s in r.skipped),
            df=frames.dataframe_to_schema(r._frame),
            config=_enc_config(r.config),
            provenance=_enc_optional(r.provenance),
        )

    def _decode_trajectory(s: schema.TrajectoryAnalysisSchema) -> TrajectoryAnalysis:
        unique: dict[tuple[int, ...], Any] = {
            _StateIndices(state): _dec_optional(val)
            for state, val in zip(s.unique_states, s.unique_results, strict=True)
        }
        frame = _restore_state_column(frames.schema_to_dataframe(s.df))
        if _DEC_FRAME.get().legacy_json:
            _compat.trajectory_scalars(unique, frame)
        return TrajectoryAnalysis(
            states=tuple(map(_StateIndices, s.states)),
            unique_results=FrozenMap(unique),
            skipped=tuple(map(_StateIndices, s.skipped)),
            _frame=frame,
            config=_compat.config_snapshot(s.config),
            provenance=_dec_optional(s.provenance),
        )

    _ENCODERS[TrajectoryAnalysis] = _encode_trajectory
    _DECODERS[schema.TrajectoryAnalysisSchema] = _decode_trajectory


def _register_landscape() -> None:
    from pyphi.landscape import LandscapeSection
    from pyphi.landscape import Perturbation

    _ENCODERS[LandscapeSection] = lambda r: schema.LandscapeSectionSchema(
        df=frames.dataframe_to_schema(r.df),
        sias=tuple(to_schema(sia) for sia in r.sias),
        skipped=tuple(_number(theta) for theta in r.skipped),
        config=_enc_config(r.config),
        provenance=_enc_optional(r.provenance),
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
        return LandscapeSection(
            df=df,
            sias=sias,
            skipped=[from_schema(t) for t in s.skipped],
            config=_compat.config_snapshot(s.config),
            provenance=_dec_optional(s.provenance),
        )

    _DECODERS[schema.LandscapeSectionSchema] = _decode_landscape_section

    def none_to_nan(value: schema.NumberSchema | None) -> float:
        # Legacy perturbations used a null for an unrecorded derivative.
        return math.nan if value is None else from_schema(value)

    _ENCODERS[Perturbation] = lambda p: schema.PerturbationSchema(
        theta=_number(p.theta),
        h=_number(p.h),
        quantity=p.quantity,
        value=_number(p.value),
        derivative=_number(p.derivative),
        left_derivative=_number(p.left_derivative),
        right_derivative=_number(p.right_derivative),
        margins={k: _number(v) for k, v in p.margins.items()},
        margin_derivatives={k: _number(v) for k, v in p.margin_derivatives.items()},
        same_regime=bool(p.same_regime),
        sias=tuple(to_schema(sia) for sia in p.sias),
        config=_enc_config(p.config),
        provenance=_enc_optional(p.provenance),
    )
    _DECODERS[schema.PerturbationSchema] = lambda s: Perturbation(
        theta=from_schema(s.theta),
        h=from_schema(s.h),
        quantity=s.quantity,
        value=none_to_nan(s.value),
        derivative=none_to_nan(s.derivative),
        left_derivative=none_to_nan(s.left_derivative),
        right_derivative=none_to_nan(s.right_derivative),
        margins={k: none_to_nan(v) for k, v in s.margins.items()},
        margin_derivatives={k: none_to_nan(v) for k, v in s.margin_derivatives.items()},
        same_regime=s.same_regime,
        sias=tuple(from_schema(sia) for sia in s.sias),
        config=_compat.config_snapshot(s.config),
        provenance=_dec_optional(s.provenance),
    )


def _register_optimization_result() -> None:
    from pyphi.optimization import OptimizationResult

    def _encode_optimization_result(r: Any) -> Any:
        return schema.OptimizationResultSchema(
            best_params=arrays.array_to_bytes(np.asarray(r.best_params, dtype=float)),
            best_objective=_number(r.best_objective),
            best_substrate=to_schema(r.best_substrate),
            best_sia=_enc_optional(r.best_sia),
            trajectory=frames.dataframe_to_schema(r.trajectory),
            bounds=tuple((_number(lo), _number(hi)) for lo, hi in r.bounds),
            seed=int(r.seed),
            goal=r.goal,
            quantity_name=r.quantity_name,
            settings=_metadata(dict(r.settings), "settings"),
            config_snapshot=_metadata(dict(r.config_snapshot), "config_snapshot"),
            n_evaluations=int(r.n_evaluations),
            n_unreachable=int(r.n_unreachable),
            config=_enc_config(r.config),
            provenance=_enc_optional(r.provenance),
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
                    value, best_sia.unit_indices, best_substrate.unit_labels
                )
                for value in trajectory["partition"]
            ]
        return OptimizationResult(
            best_params=arrays.bytes_to_array(s.best_params),
            best_objective=math.nan
            if s.best_objective is None
            else from_schema(s.best_objective),
            best_substrate=best_substrate,
            best_sia=best_sia,
            trajectory=trajectory,
            bounds=[(from_schema(lo), from_schema(hi)) for lo, hi in s.bounds],
            seed=s.seed,
            goal=_compat.renamed(s, "goal", "direction"),
            quantity_name=_compat.renamed(s, "quantity_name", "objective_name"),
            settings=s.settings,
            config_snapshot=s.config_snapshot,
            n_evaluations=s.n_evaluations,
            n_unreachable=s.n_unreachable,
            config=_compat.config_snapshot(s.config),
            provenance=_dec_optional(s.provenance),
        )

    _DECODERS[schema.OptimizationResultSchema] = _decode_optimization_result


_REGISTERED = False
_REGISTRATION_LOCK = threading.Lock()


def _ensure_registered() -> None:
    """Set up the conversion functions the first time that one is needed.

    This imports most of PyPhi, so it isn't done when :mod:`pyphi.serialize` is
    imported. The lock keeps another thread from seeing only some of the
    functions.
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
    from ._campaign import _register_campaign
    from ._matching import _register_matching

    _register_direction()
    _register_scalars()
    _register_distance_result()
    _register_unit_labels()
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
    _register_matching()
