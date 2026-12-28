"""Store parts that several objects share once, and refer to them by position."""

from collections.abc import Iterable
from collections.abc import Sequence
from typing import Any

from . import schema


def _check_position(position: Any, size: int, field: str) -> None:
    if type(position) is not int or not 0 <= position < size:
        raise ValueError(
            f"{field} holds {position!r}, which is not a position in a "
            f"sequence of {size} items"
        )


def positions(values: Iterable[Any], size: int, field: str) -> tuple[int, ...]:
    """Check stored positions in a sequence of ``size`` items and return them.

    Python reads a negative position from the end of a sequence, so a damaged
    file could otherwise give the wrong item without an error.

    Parameters
    ----------
    values : iterable
        The stored positions.
    size : int
        The length of the sequence.
    field : str
        The name of the stored field, for the error message.

    Returns
    -------
    tuple of int
        The positions, unchanged.

    Raises
    ------
    ValueError
        If a value is not an integer in ``range(size)``, or occurs more than
        once.
    """
    positions = tuple(values)
    for position in positions:
        _check_position(position, size, field)
    if len(set(positions)) != len(positions):
        raise ValueError(f"{field} repeats a position: {list(positions)}")
    return positions


def at[T](items: Sequence[T], index: int, field: str) -> T:
    """Return the item at a stored position, refusing negative ones."""
    _check_position(index, len(items), field)
    return items[index]


# Only visit already materialized links. Reading a public MICE property
# here could create fresh wrappers for its peers on every traversal.
RIA_FIELDS = ("_state_ties", "_partition_ties")
MICE_FIELDS = (*RIA_FIELDS, "_purview_ties")
AC_RIA_FIELDS = ("_partition_ties",)
AC_SIA_FIELDS = ("_partition_ties", "_nexus_ties")


def _symbolic_owner(group: Any) -> Any:
    """Return the first member of a set of ties that is stored as a rule, or None."""
    from pyphi.models._lazy_ties import MappedMiceTieSequence
    from pyphi.models._lazy_ties import PartitionTieSequence

    if isinstance(group, PartitionTieSequence):
        return group.winner
    if isinstance(group, MappedMiceTieSequence):
        return group.owner
    return None


class TieTable:
    """Collects tied objects, so that each object and each group is stored once.

    A group of ties need not contain the object that refers to it, and the
    members of a group can refer to different groups.
    """

    def __init__(self, roots: Iterable[Any]) -> None:
        self.nodes: list[Any] = []
        self.indices: dict[int, int] = {}
        self.groups: list[tuple[int, ...]] = []
        self._by_group: dict[int, int] = {}
        self._list_groups: list[int] = []
        # Pin transient group containers (e.g. singleton views from untied
        # properties) so Python cannot recycle their id() during discovery.
        self._keepalive: list[Any] = []
        for root in roots:
            self._visit(root)

    def _visit(self, node: Any) -> int:
        key = id(node)
        if key not in self.indices:
            self.indices[key] = len(self.nodes)
            self.nodes.append(node)
        return self.indices[key]

    def group(self, members: Iterable[Any]) -> int:
        """Add a group and return its position. Its members are added too."""
        key = id(members)
        if key not in self._by_group:
            self._keepalive.append(members)
            row = tuple(self._visit(peer) for peer in members)
            if len(set(row)) != len(row):
                raise ValueError("a tie group repeats a member")
            if isinstance(members, list):
                self._list_groups.append(len(self.groups))
            self._by_group[key] = len(self.groups)
            self.groups.append(row)
        return self._by_group[key]

    def _link(self, group: Any) -> int | schema.PartitionOwnerSchema | None:
        if group is None:
            return None
        winner = _symbolic_owner(group)
        if winner is not None:
            return schema.PartitionOwnerSchema(self._visit(winner))
        return self.group(group)

    def links(self, fields: tuple[str, ...]) -> tuple[tuple[Any, ...], ...]:
        """Return the positions of the groups that each object refers to."""
        return tuple(
            tuple(
                self._link(
                    (node,)
                    if fields == RIA_FIELDS and getattr(node, name) is None
                    else getattr(node, name)
                )
                for name in fields
            )
            for node in self.nodes
        )

    def pack(self, peers: Iterable[Any], links: tuple) -> schema.TieTableSchema:
        """Return the stored form of the table."""
        return schema.TieTableSchema(
            peers=tuple(peers),
            groups=tuple(self.groups),
            links=links,
            list_groups=tuple(self._list_groups),
        )


def attach_ties(nodes: list[Any], table: Any, fields: tuple[str, ...]) -> None:
    """Restore the ties among objects that have all been created."""
    if len(table.links) != len(nodes):
        raise ValueError("the number of tie links must match the number of objects")
    lists = set(positions(table.list_groups, len(table.groups), "ties.list_groups"))
    groups = []
    for j, row in enumerate(table.groups):
        items = [nodes[i] for i in positions(row, len(nodes), f"ties.groups[{j}]")]
        groups.append(items if j in lists else tuple(items))
    symbolic = []
    for i, (node, row) in enumerate(zip(nodes, table.links, strict=True)):
        for name, index in zip(fields, row, strict=True):
            if isinstance(index, schema.PartitionOwnerSchema):
                symbolic.append((node, at(nodes, index.row, "partition_owner.row")))
                continue
            if name == "_partition_ties" and fields == RIA_FIELDS and index is None:
                # A provisional format 4 family stores the descriptor on each row.
                if _symbolic_owner(node._partition_ties) is None:
                    raise ValueError("missing RIA partition group")
                continue
            members = None if index is None else at(groups, index, f"ties.links[{i}]")
            # Some results are frozen and some setters propagate a selection
            # to other groups. These are the final links, including cycles.
            object.__setattr__(node, name, members)

    # Every ordinary state and purview group is now in place. A MICE
    # owner can create its view from the already restored RIA graph.
    for node, owner in symbolic:
        group = owner.partition_ties
        if _symbolic_owner(group) is not owner:
            raise ValueError("invalid symbolic partition owner")
        if fields == MICE_FIELDS:
            if node.ria.partition_ties is not owner.ria.partition_ties:
                raise ValueError("MICE and RIA partition owners disagree")
        elif node is not owner and node not in group:
            raise ValueError("RIA is outside its symbolic partition family")
        object.__setattr__(node, "_partition_ties", group)


class StateReferences:
    """Remembers which specified states are already stored, and where."""

    def __init__(self) -> None:
        self._seen: dict[int, schema.SpecifiedStateRefSchema] = {}

    def reference(self, spec: Any, row: int) -> schema.SpecifiedStateRefSchema | None:
        """Return where a state is stored, or None after recording it as stored here."""
        if spec is None:
            return None
        if (ref := self._seen.get(id(spec))) is not None:
            return ref
        self._seen[id(spec)] = schema.SpecifiedStateRefSchema(row)
        for index, peer in enumerate(spec.ties):
            self._seen.setdefault(id(peer), schema.SpecifiedStateRefSchema(row, index))
        return None


def state(ref: schema.SpecifiedStateRefSchema, earlier: list[Any]) -> Any:
    """Return the specified state that a reference stands for."""
    spec = at(earlier, ref.ria, "specified_state.ria").specified_state
    if spec is None:
        raise ValueError("specified_state.ria names an RIA without a specified state")
    if ref.tie is None:
        return spec
    return at(spec.ties, ref.tie, "specified_state.tie")
