"""Partition and edge-cut value types.

Two distinct mathematical concepts share this module's
:class:`_PartitionBase` interface:

**Vertex partitions** (IIT 4.0 paper terminology):

- :class:`DirectedBipartition` — a directed bipartition of an index set
  (Θ(S), Eq. 14-18). Stores ``(direction, from_nodes, to_nodes)``.
- :class:`JointPartition` — a sequence of :class:`Part` blocks, each a
  ``(mechanism, purview)`` pair (Θ(M,Z), Albantakis et al. 2023, Eq. 38). Subclasses
  :class:`JointBipartition` (k=2) and :class:`JointTripartition` (k=3,
  wedge constraint).
- :class:`DirectedJointPartition` — a :class:`JointPartition` together
  with a :class:`Direction`, used for AC (Ψ, Eq. 7 of Albantakis et al.
  2019) and for disintegrating partitions (Θ(M,Z), Eq. 38 of IIT 4.0).
- :class:`DirectedSetPartition` — a k-way set partition with per-part
  direction.

**Edge cuts** (graph theory terminology):

- :class:`EdgeCut` — an explicit n by n binary severance matrix.
- :class:`TotalCut` — all edges severed (boundary).
- :class:`NullCut` — no edges severed (identity).

A vertex partition *induces* an edge cut: every concrete
:class:`_PartitionBase` exposes :meth:`cut_matrix(n)` returning the
binary matrix of severed connections. :meth:`apply_cut(cm)` applies
the induced cut to a connectivity matrix.

The boundary classes (:class:`CompleteJointPartition`,
:class:`AtomicJointPartition`) live in :mod:`pyphi.partition` alongside
the partition generators.

**Use-case mapping:**

- IIT 3.0 / IIT 4.0 SIA partitioning → :class:`DirectedBipartition` and
  :class:`DirectedSetPartition` (via the ``DIRECTED_BI``, ``SET_UNI/BI``,
  etc. scheme registries).
- IIT 4.0 system SIA general scheme → :class:`EdgeCut` (matrix-based).
- IIT 4.0 mechanism MIP search → :class:`JointPartition` and subclasses
  (via the ``BI``, ``TRI``, ``ALL`` mechanism partition schemes).
- Actual causation distinction finding → :class:`DirectedJointPartition`.
"""

from __future__ import annotations

import math
from collections.abc import Iterable
from collections.abc import Iterator
from collections.abc import Sequence
from dataclasses import dataclass
from dataclasses import field
from itertools import chain
from itertools import pairwise
from typing import TYPE_CHECKING
from typing import Any
from typing import Self
from typing import overload

import numpy as np
from numpy.typing import NDArray

from pyphi import connectivity
from pyphi import utils
from pyphi.direction import Direction
from pyphi.display import Description
from pyphi.display import Displayable
from pyphi.display import Inline
from pyphi.display import Row
from pyphi.display import Section
from pyphi.display import Table
from pyphi.models.pandas import ToPandasMixin

from . import cmp
from . import fmt
from .frozen import Frozen

if TYPE_CHECKING:
    # Imported for annotations only: ``pyphi.labels`` imports this package,
    # so a runtime import here would fail whenever ``pyphi.labels`` is the
    # first of the two to be imported.
    from pyphi.labels import NodeLabels

# Constructors of the partition classes write their fields through this,
# since assignment on an instance is refused (see :class:`Frozen`).
_set = object.__setattr__

_CUT_MARK = "✕"
_NO_CUT_MARK = "·"


def _cut_grid(partition: _PartitionBase) -> Table:
    """Labeled grid of severed connections: rows = from-node, cols = to-node.

    A cell is ``✕`` when the directed edge from→to is severed, ``·`` otherwise.
    Built from :meth:`removed_edges`; capped to 16×16 for large partitions.
    """
    from pyphi.core.tpm import _display

    indices = list(partition.indices)
    removed = partition.removed_edges()
    labels = [fmt.fmt_nodes((i,), partition.node_labels) for i in indices]
    return _display.matrix_grid(
        labels,
        lambda r, c: _CUT_MARK if (indices[r], indices[c]) in removed else _NO_CUT_MARK,
    )


def _partition_description(partition: _PartitionBase, concise: str) -> Description:
    """Universal rich card for a partition: shorthand headline + cut grid.

    ``concise`` is the per-type one-line shorthand (also used as ``compact``
    for embedding and low-verbosity display).
    """
    direction = getattr(partition, "direction", None)
    title = type(partition).__name__
    tone = None
    if direction is not None:
        dname = direction.name.lower()
        title = f"{title} · {dname}"
        if dname in ("cause", "effect"):
            tone = dname
    sections = [Section(body=(Inline(concise),))]
    if partition.removed_edges():
        sections.append(
            Section(
                label="Severed connections",
                rows=(Row("Connections cut", partition.num_connections_cut()),),
                body=(_cut_grid(partition),),
            )
        )
    else:
        sections.append(
            Section(
                label="Severed connections",
                rows=(Row("Connections cut", 0),),
            )
        )
    return Description(title=title, sections=tuple(sections), compact=concise, tone=tone)


def concise_partition(partition: _PartitionBase) -> str:
    """One-line shorthand for a partition (for embedding in other cards)."""
    return partition._concise()


def _summed_log2_alphabet(
    sources: Iterable[tuple[int, int]], alphabet_sizes: Sequence[int]
) -> int | float:
    """Return the sum of log₂ k over severed connections, grouped by source.

    Parameters
    ----------
    sources : Iterable[tuple[int, int]]
        Pairs ``(unit, count)``: a source unit and the number of severed
        connections that leave it.
    alphabet_sizes : Sequence[int]
        The number of states of each unit, indexed by unit.

    Returns
    -------
    int or float
        ``Σ count · log₂ k_unit``. An ``int``, the number of connections,
        when every source unit is binary.

    Notes
    -----
    Connections are first counted per alphabet size and the terms are then
    added in order of alphabet size with :func:`math.fsum`, so the result
    does not depend on the order of the connections, and a partition whose
    sources all have ``k`` states gets exactly ``count · log₂ k``.
    """
    counts: dict[int, int] = {}
    for unit, count in sources:
        size = int(alphabet_sizes[unit])
        counts[size] = counts.get(size, 0) + int(count)
    if all(size == 2 for size in counts):
        return sum(counts.values())
    return math.fsum(count * math.log2(size) for size, count in sorted(counts.items()))


def _ascending_order(node_indices: tuple[int, ...]) -> list[int] | None:
    """Return the positions that sort ``node_indices`` ascending.

    Returns
    -------
    list[int] or None
        ``order`` such that ``[node_indices[k] for k in order]`` is
        ascending, or ``None`` when ``node_indices`` is already ascending.
    """
    if all(a <= b for a, b in pairwise(node_indices)):
        return None
    return sorted(range(len(node_indices)), key=node_indices.__getitem__)


class _PartitionBase(Frozen, ToPandasMixin):
    """Base class for partitions and edge cuts.

    Concrete subclasses implement :meth:`cut_matrix` and the
    :attr:`indices` property. :meth:`apply_cut`, :meth:`cuts_connections`,
    :meth:`splits_mechanism`, and :meth:`all_cut_mechanisms` are derived.

    Partitions are immutable: assigning to an attribute of one raises
    :class:`dataclasses.FrozenInstanceError`.
    """

    node_labels: NodeLabels | None

    def _to_pandas(self):
        import pandas as pd

        indices = list(self.indices)
        n = (max(indices) + 1) if indices else 0
        matrix = self.cut_matrix(n)
        labels = [str(fmt.fmt_nodes((i,), self.node_labels)) for i in indices]
        sub = matrix[np.ix_(indices, indices)] if indices else matrix
        return pd.DataFrame(sub, index=pd.Index(labels), columns=pd.Index(labels))

    def _severed(self) -> str:
        """The severed connections, as ``A→B, B→A`` in index order."""
        n_cut = self.num_connections_cut()
        if n_cut > 24:
            return f"{n_cut:,} connections"

        def label(i: int) -> str:
            return fmt.fmt_nodes((i,), self.node_labels)

        return ", ".join(
            f"{label(a)}→{label(b)}" for a, b in sorted(self.removed_edges())
        )

    def _concise(self) -> str:
        """One-line shorthand for embedding; overridden by each concrete type."""
        raise NotImplementedError

    def __lt__(self, other: object) -> bool:
        """Total order by induced-cut bytes (:meth:`lex_key`).

        This is the deterministic order already used for tie-breaking
        (``PARTITION_LEX``, the SIA sort key). ``__eq__``/``__hash__`` are
        defined per subclass and unchanged; partitions with identical induced
        cuts but distinct structure sort as equal-rank, so all four
        comparison operators are defined on ``lex_key`` directly. For the
        refinement relation use :meth:`refines`/:meth:`coarsens`, NOT ``<``.
        """
        if not isinstance(other, _PartitionBase):
            return NotImplemented
        return self.lex_key() < other.lex_key()

    def __le__(self, other: object) -> bool:
        if not isinstance(other, _PartitionBase):
            return NotImplemented
        return self.lex_key() <= other.lex_key()

    def __gt__(self, other: object) -> bool:
        if not isinstance(other, _PartitionBase):
            return NotImplemented
        return self.lex_key() > other.lex_key()

    def __ge__(self, other: object) -> bool:
        if not isinstance(other, _PartitionBase):
            return NotImplemented
        return self.lex_key() >= other.lex_key()

    @property
    def indices(self) -> tuple[int, ...]:
        """Indices of the partitioned nodes."""
        raise NotImplementedError

    def cut_matrix(self, n: int) -> NDArray[np.int_]:
        """Return the binary edge-cut matrix induced by this partition.

        ``cut_matrix[a, b] == 1`` iff the directed connection a→b is
        severed.

        Parameters
        ----------
        n : int
            The size of the substrate.
        """
        raise NotImplementedError

    @property
    def is_null(self) -> bool:
        """``True`` if this partition severs no connections."""
        return False

    def apply_cut(self, cm: NDArray[np.int_]) -> NDArray[np.int_]:
        """Return ``cm`` with the partition's induced edge cut removed.

        Parameters
        ----------
        cm : numpy.ndarray
            A connectivity matrix.
        """
        inverse = np.logical_not(self.cut_matrix(cm.shape[0])).astype(int)
        return cm * inverse

    def cuts_connections(self, a: tuple[int, ...], b: tuple[int, ...]) -> bool:
        """Whether this partition severs any connection from ``a`` to ``b``."""
        if not a or not b:
            return False
        n = max(self.indices + a + b) + 1
        return bool(self.cut_matrix(n)[np.ix_(a, b)].any())

    def splits_mechanism(self, mechanism: tuple[int, ...]) -> bool:
        """Whether this partition splits ``mechanism`` across its parts."""
        return self.cuts_connections(mechanism, mechanism)

    def all_cut_mechanisms(self) -> Iterator[tuple[int, ...]]:
        """Yield all mechanisms with elements split by this partition."""
        for mechanism in utils.powerset(self.indices, nonempty=True):
            if self.splits_mechanism(mechanism):
                yield mechanism

    def lex_key(self) -> bytes:
        """Canonical sortable bytes representation of the induced edge cut.

        Two partitions producing the same edge cut on the same node set
        sort identically. For an empty edge cut, returns ``b""`` so it
        sorts before any non-empty cut.
        """
        if self.is_null:
            return b""
        indices = self.indices
        if not indices:
            return b""
        return self.cut_matrix(max(indices) + 1).astype(np.uint8).tobytes()

    def removed_edges(self) -> frozenset[tuple[int, int]]:
        """The set of directed edges ``(from, to)`` this partition severs.

        Default derivation from :meth:`cut_matrix`; concrete subclasses
        override with an equivalent structural form that avoids materializing
        the full ``n x n`` matrix. The two forms agree.
        """
        indices = self.indices
        if not indices:
            return frozenset()
        matrix = self.cut_matrix(max(indices) + 1)
        return frozenset((int(a), int(b)) for a, b in np.argwhere(matrix))

    def num_connections_cut(self) -> int:
        """Number of directed connections severed.

        Over binary units this is the denominator of the φ normalization
        (Albantakis et al. 2023, Eqs. 23 and 43); see
        :meth:`max_possible_phi` for units with any number of states.
        """
        return len(self.removed_edges())

    def _severed_sources(
        self,
        direction: Direction | None,  # noqa: ARG002
    ) -> Iterable[tuple[int, int]]:
        """Pairs ``(unit, count)``: each unit at the earlier end of a severed
        connection, with the number of severed connections that leave it."""
        counts: dict[int, int] = {}
        for source, _ in self.removed_edges():
            counts[source] = counts.get(source, 0) + 1
        return counts.items()

    def max_possible_phi(
        self,
        alphabet_sizes: Sequence[int] | None = None,
        direction: Direction | None = None,
    ) -> int | float:
        """The maximum possible integrated information over this partition.

        This is the denominator by which φ is normalized when partitions
        are compared (Albantakis et al. 2023, Eqs. 23 and 43): the largest
        value φ can take over this partition for any transition probability
        matrix.

        Parameters
        ----------
        alphabet_sizes : Sequence[int], optional
            The number of states of each unit, indexed by unit index. When
            omitted, every unit is taken to be binary.
        direction : Direction, optional
            The causal direction in which the partition is evaluated.
            Required, when ``alphabet_sizes`` is given, by partitions of a
            mechanism-purview pair, whose severed connections run from the
            mechanism to the purview in the effect direction and from the
            purview to the mechanism in the cause direction. Partitions
            that store their connections with a fixed orientation ignore
            it.

        Returns
        -------
        int or float
            ``Σ log₂ k_a`` over the severed connections a→b, in bits, where
            ``k_a`` is the number of states of the unit a at the earlier
            end of the connection. Over binary units this is the number of
            severed connections, returned as an ``int``.

        Notes
        -----
        Marshall et al. (2023), Theorem 1, give the maximum over a
        directional partition θ of a system as ``Σᵢ |S⁽ⁱ⁾||X⁽ⁱ⁾|``, the
        number of severed connections. Their proof (Appendix B) first
        bounds φ by ``Σᵢ Σ_{Sⱼ ∈ S⁽ⁱ⁾} log|Ω_{X⁽ⁱ⁾}|``, where ``Ω_{X⁽ⁱ⁾}``
        is the set of joint states of the units whose outputs to part
        ``S⁽ⁱ⁾`` are cut, and then uses ``log₂|Ω_X| = |X|``, which holds
        only for binary units. For units with any number of states
        ``log₂|Ω_X| = Σ_{a ∈ X} log₂ k_a``, so each severed connection
        contributes the log₂ of the number of states of its source unit.
        The bound is attained by a deterministic unit whose specified state
        follows from exactly one joint state of its severed inputs.

        The same argument applies to a mechanism and purview, where the
        unit that is noised by the partition is also the earlier one: the
        mechanism unit for effects and the purview unit for causes.

        References
        ----------
        .. [1] Marshall W, Grasso M, Mayner WGP, Zaeemzadeh A, Barbosa LS,
           Chastain E, Findlay G, Sasai S, Albantakis L, Tononi G (2023).
           System integrated information. Entropy 25(2): 334.
        """
        if alphabet_sizes is None:
            return self.num_connections_cut()
        return _summed_log2_alphabet(self._severed_sources(direction), alphabet_sizes)

    def refines(self, other: _PartitionBase) -> bool:
        """Whether this is *finer-or-equal* to ``other``.

        A partition is finer when it severs more connections, so refinement
        is **superset** of :meth:`removed_edges`. This is a *partial* order:
        two partitions can be incomparable (neither refines the other). It is
        NOT a total order and must not be used as a ``sorted``/``min`` key —
        use ``<`` (the ``lex_key`` total order) for that.
        """
        return self.removed_edges() >= other.removed_edges()

    def coarsens(self, other: _PartitionBase) -> bool:
        """Whether this is *coarser-or-equal* to ``other`` (inverse of
        :meth:`refines`)."""
        return other.refines(self)


class NullCut(Displayable, _PartitionBase):
    """The empty edge cut: no connections severed."""

    _indices: tuple[int, ...]
    node_labels: NodeLabels | None

    def __init__(
        self, indices: tuple[int, ...], node_labels: NodeLabels | None = None
    ) -> None:
        _set(self, "_indices", indices)
        _set(self, "node_labels", node_labels)

    @property
    def is_null(self) -> bool:
        return True

    @property
    def indices(self) -> tuple[int, ...]:
        return self._indices

    def cut_matrix(self, n: int) -> NDArray[np.int_]:
        return np.zeros((n, n), dtype=int)

    def cuts_connections(
        self,
        a: tuple[int, ...],  # noqa: ARG002
        b: tuple[int, ...],  # noqa: ARG002
    ) -> bool:
        return False

    def removed_edges(self) -> frozenset[tuple[int, int]]:
        return frozenset()

    def num_connections_cut(self) -> int:
        return 0

    def _concise(self) -> str:
        return f"NullCut({self.indices})"

    def _describe(self, verbosity: int) -> Description:  # noqa: ARG002
        return _partition_description(self, self._concise())

    @cmp.sametype
    def __eq__(self, other: object) -> bool:
        # ``cmp.sametype`` guarantees that ``other`` has this class.
        return self.indices == other.indices  # pyright: ignore[reportAttributeAccessIssue]

    def __hash__(self) -> int:
        return hash(self.indices)


class DirectedBipartition(Displayable, _PartitionBase):
    """A directed bipartition of an index set.

    Severs connections from ``from_nodes`` to ``to_nodes`` in a causal
    ``direction`` (CAUSE or EFFECT). Corresponds to θ ∈ Θ(S) in IIT 4.0
    Eq. 14-18 in the bipartite case.

    Attributes
    ----------
    direction : Direction
        The causal direction of the cut.
    from_nodes : tuple[int, ...]
        Source side; connections from these to ``to_nodes`` are severed.
    to_nodes : tuple[int, ...]
        Target side; connections from ``from_nodes`` to these are severed.
    node_labels : NodeLabels or None
        Optional labels for pretty-printing.
    """

    __slots__ = ("direction", "from_nodes", "node_labels", "to_nodes")

    direction: Direction
    from_nodes: tuple[int, ...]
    to_nodes: tuple[int, ...]
    node_labels: NodeLabels | None

    def __init__(
        self,
        direction: Direction,
        from_nodes: tuple[int, ...],
        to_nodes: tuple[int, ...],
        node_labels: NodeLabels | None = None,
    ) -> None:
        _set(self, "direction", direction)
        _set(self, "from_nodes", from_nodes)
        _set(self, "to_nodes", to_nodes)
        _set(self, "node_labels", node_labels)

    @property
    def indices(self) -> tuple[int, ...]:
        return tuple(sorted(set(self.from_nodes + self.to_nodes)))

    def cut_matrix(self, n: int) -> NDArray[np.int_]:
        """Connections from ``from_nodes`` to ``to_nodes`` are severed.

        Examples
        --------
        >>> from pyphi.direction import Direction
        >>> sp = DirectedBipartition(Direction.EFFECT, (1,), (2,))
        >>> sp.cut_matrix(3)
        array([[0, 0, 0],
               [0, 0, 1],
               [0, 0, 0]])
        """
        return connectivity.relevant_connections(
            n, self.from_nodes, self.to_nodes
        ).astype(np.int_)

    def cuts_connections(self, a: tuple[int, ...], b: tuple[int, ...]) -> bool:
        if not a or not b:
            return False
        return not set(a).isdisjoint(self.from_nodes) and not set(b).isdisjoint(
            self.to_nodes
        )

    def removed_edges(self) -> frozenset[tuple[int, int]]:
        # relevant_connections sets cm[f, t] = 1 for f in from_nodes,
        # t in to_nodes (see connectivity.relevant_connections).
        return frozenset((f, t) for f in self.from_nodes for t in self.to_nodes)

    def num_connections_cut(self) -> int:
        return len(set(self.from_nodes)) * len(set(self.to_nodes))

    def _severed_sources(
        self,
        direction: Direction | None,  # noqa: ARG002
    ) -> Iterable[tuple[int, int]]:
        targets = len(set(self.to_nodes))
        return [(source, targets) for source in set(self.from_nodes)]

    @cmp.sametype
    def __eq__(self, other: object) -> bool:
        return (
            # ``cmp.sametype`` guarantees that ``other`` has this class.
            self.direction == other.direction  # pyright: ignore[reportAttributeAccessIssue]
            and self.from_nodes == other.from_nodes  # pyright: ignore[reportAttributeAccessIssue]
            and self.to_nodes == other.to_nodes  # pyright: ignore[reportAttributeAccessIssue]
        )

    def __hash__(self) -> int:
        return hash((self.direction, self.from_nodes, self.to_nodes))

    def __len__(self) -> int:
        return 2

    def _concise(self) -> str:
        return fmt.fmt_partition_arrow(self, direction=self.direction)

    def _describe(self, verbosity: int) -> Description:  # noqa: ARG002
        return _partition_description(self, self._concise())


class DirectedJointPartition(Displayable, _PartitionBase):
    """A joint partition with a causal direction.

    Wraps a :class:`JointPartition` with a :class:`Direction`. Corresponds
    to disintegrating partitions Θ(M,Z) in IIT 4.0 Eq. 38 and to AC
    partitions ψ in Albantakis et al. 2019 Eq. 7.

    Attributes
    ----------
    direction : Direction
        Causal direction of the induced edge cut.
    partition : JointPartition
        The joint partition (sequence of (mechanism, purview) parts).
    node_labels : NodeLabels or None
        Optional labels for pretty-printing.
    """

    direction: Direction
    partition: JointPartition
    node_labels: NodeLabels | None

    def __init__(
        self,
        direction: Direction,
        partition: JointPartition,
        node_labels: NodeLabels | None = None,
    ) -> None:
        _set(self, "direction", direction)
        _set(self, "partition", partition)
        _set(self, "node_labels", node_labels)

    @property
    def indices(self) -> tuple[int, ...]:
        return tuple(sorted(set(self.partition.mechanism + self.partition.purview)))

    def cut_matrix(self, n: int) -> NDArray[np.int_]:
        # Severed edges run only into the whole partition's receiving side
        # (the purview under ψ's direction ordering), not into every index
        # the partition touches.
        _, whole_to = self.direction.order(
            self.partition.mechanism, self.partition.purview
        )
        cm = np.zeros((n, n), dtype=int)
        for part in self.partition:
            from_, to = self.direction.order(part.mechanism, part.purview)
            external = tuple(set(whole_to) - set(to))
            cm[np.ix_(from_, external)] = 1
        return cm

    def removed_edges(self) -> frozenset[tuple[int, int]]:
        _, whole_to = self.direction.order(
            self.partition.mechanism, self.partition.purview
        )
        receiving = set(whole_to)
        edges: set[tuple[int, int]] = set()
        for part in self.partition:
            from_, to = self.direction.order(part.mechanism, part.purview)
            external = receiving - set(to)
            edges.update((f, e) for f in from_ for e in external)
        return frozenset(edges)

    @cmp.sametype
    def __eq__(self, other: object) -> bool:
        # ``cmp.sametype`` guarantees that ``other`` has this class.
        return self.partition == other.partition and self.direction == other.direction  # pyright: ignore[reportAttributeAccessIssue]

    def __hash__(self) -> int:
        return hash((self.direction, self.partition))

    def _concise(self) -> str:
        return f"DirectedJointPartition {self.direction} ({self._severed()})"

    def _describe(self, verbosity: int) -> Description:  # noqa: ARG002
        return _partition_description(self, self._concise())


class EdgeCut(Displayable, _PartitionBase):
    """An edge cut specified by an explicit binary severance matrix.

    Stores ``(node_indices, _cut_matrix)`` where ``_cut_matrix[i, j] == 1``
    indicates that the connection from node ``node_indices[i]`` to
    ``node_indices[j]`` is severed. The full n by n cut matrix is produced
    by embedding ``_cut_matrix`` at the rows/cols corresponding to
    ``node_indices``.

    Notes
    -----
    The stored form is canonical: ``node_indices`` is ascending, and the
    rows and columns of the matrix follow it. A cut given with its indices
    in another order is reordered on construction, so two descriptions of
    the same severed connections are equal and hash equally. The stored
    matrix is a read-only copy of the one given.
    """

    node_indices: tuple[int, ...]
    _cut_matrix: NDArray[np.int_]
    node_labels: NodeLabels | None
    _hash: int | None

    def __init__(
        self,
        node_indices: tuple[int, ...],
        cut_matrix: NDArray[np.int_],
        node_labels: NodeLabels | None = None,
    ) -> None:
        node_indices = tuple(node_indices)
        matrix = np.array(cut_matrix)
        order = _ascending_order(node_indices)
        if order is not None:
            node_indices = tuple(node_indices[k] for k in order)
            matrix = matrix[np.ix_(order, order)]
        matrix.flags.writeable = False
        _set(self, "node_indices", node_indices)
        _set(self, "_cut_matrix", matrix)
        _set(self, "node_labels", node_labels)
        _set(self, "_hash", None)

    def __setstate__(self, state: Any) -> None:
        super().__setstate__(state)
        # An unpickled array is writeable; restore the read-only flag.
        self._cut_matrix.flags.writeable = False
        _set(self, "_hash", None)

    def relabel(
        self,
        node_indices: tuple[int, ...],
        node_labels: NodeLabels | None = None,
    ) -> EdgeCut:
        """Return this cut with its nodes renamed.

        Parameters
        ----------
        node_indices : tuple[int, ...]
            The new index of each node, aligned with :attr:`node_indices`:
            the node at position ``k`` is renamed to ``node_indices[k]``.
        node_labels : NodeLabels, optional
            Labels for the renamed nodes. Defaults to this cut's labels.

        Returns
        -------
        EdgeCut
            The cut that severs the same connections between the renamed
            nodes, in canonical form.

        Raises
        ------
        ValueError
            If ``node_indices`` does not have one entry per node.
        """
        return EdgeCut(
            self._relabeled_indices(node_indices),
            self._cut_matrix,
            node_labels=self.node_labels if node_labels is None else node_labels,
        )

    def _relabeled_indices(self, node_indices: tuple[int, ...]) -> tuple[int, ...]:
        if len(node_indices) != len(self.node_indices):
            raise ValueError("New node indices must have same length as the old.")
        return tuple(node_indices)

    def normalization_factor(self, alphabet_sizes: Sequence[int] | None = None) -> float:
        """Return the factor that normalizes φ over this cut.

        Parameters
        ----------
        alphabet_sizes : Sequence[int], optional
            The number of states of each unit, indexed by unit index. When
            omitted, every unit is taken to be binary.

        Returns
        -------
        float
            One over :meth:`max_possible_phi`; over binary units, one over
            the number of severed connections.
        """
        if alphabet_sizes is None:
            total = self.num_connections_cut()
            return float(1 / total) if total else 1.0
        maximum = self.max_possible_phi(alphabet_sizes)
        return float(1 / maximum) if maximum else 1.0

    def _severed_sources(
        self,
        direction: Direction | None,  # noqa: ARG002
    ) -> Iterable[tuple[int, int]]:
        # Row ``i`` of the matrix lists the connections leaving
        # ``node_indices[i]``.
        return [
            (unit, int(count))
            for unit, count in zip(
                self.node_indices, self._cut_matrix.sum(axis=1), strict=True
            )
            if count
        ]

    @property
    def indices(self) -> tuple[int, ...]:
        return self.node_indices

    def cut_matrix(self, n: int) -> NDArray[np.int_]:
        cm = np.zeros([n, n], dtype=int)
        cm[np.ix_(self.node_indices, self.node_indices)] = self._cut_matrix
        return cm

    def cuts_connections(self, a: tuple[int, ...], b: tuple[int, ...]) -> bool:
        idx = self.node_indices
        if not a or not b or not idx:
            return False
        n = len(idx)
        if idx[0] == 0 and idx[-1] == n - 1 and idx == tuple(range(n)):
            rows = [u for u in a if 0 <= u < n]
            cols = [v for v in b if 0 <= v < n]
        else:
            pos = {u: i for i, u in enumerate(idx)}
            rows = [pos[u] for u in a if u in pos]
            cols = [pos[v] for v in b if v in pos]
        if not rows or not cols:
            return False
        cm = self._cut_matrix
        if len(rows) * len(cols) <= 64:
            return any(cm.item(r, c) for r in rows for c in cols)
        return bool(cm[np.ix_(rows, cols)].any())

    def lex_key(self) -> bytes:
        idx = self.node_indices
        if not idx:
            return b""
        n = len(idx)
        if idx[0] == 0 and idx[-1] == n - 1 and idx == tuple(range(n)):
            return self._cut_matrix.astype(np.uint8, order="C").tobytes()
        size = idx[-1] + 1
        cm = np.zeros((size, size), dtype=np.uint8)
        cm[np.ix_(idx, idx)] = self._cut_matrix
        return cm.tobytes()

    def removed_edges(self) -> frozenset[tuple[int, int]]:
        idx = self.node_indices
        return frozenset((idx[i], idx[j]) for i, j in np.argwhere(self._cut_matrix))

    def num_connections_cut(self) -> int:
        return int(np.count_nonzero(self._cut_matrix))

    @cmp.sametype
    def __eq__(self, other: object) -> bool:
        return (
            # ``cmp.sametype`` guarantees that ``other`` has this class.
            self.node_indices == other.node_indices  # pyright: ignore[reportAttributeAccessIssue]
            and np.array_equal(
                self._cut_matrix,
                other._cut_matrix,  # pyright: ignore[reportAttributeAccessIssue]
            )
        )

    def __hash__(self) -> int:
        cached = self._hash
        if cached is None:
            # Normalize the matrix dtype before hashing: __eq__ uses
            # np.array_equal, which compares values regardless of dtype, so the
            # hash must not distinguish dtypes either.
            cached = hash(
                (self.node_indices, utils.np_hash(self._cut_matrix.astype(bool)))
            )
            _set(self, "_hash", cached)
        return cached

    def _concise(self) -> str:
        return f"EdgeCut ({self._severed()})"

    def _describe(self, verbosity: int) -> Description:  # noqa: ARG002
        return _partition_description(self, self._concise())


class TotalCut(EdgeCut):
    """The total cut: every connection severed, self-loops included.

    Represents total unconstraining of the system's cause-effect power —
    every unit's inputs, including its own past state, are marginalized.
    This is stronger than the all-singletons member of the directional
    partition family (which the set-partition enumeration yields with
    self-loops intact): a single unit is severed from itself only here.
    It is therefore the sole irreducibility test for a single-unit
    system, and an optional MIP candidate for larger systems (via
    ``system_partition_include_total`` and the edge-cut schemes).

    Normalized by the inherited rule: one over the maximum φ the cut could
    achieve (Marshall et al. 2023, Theorem 1), which is log₂ of the number
    of states of the source unit for each severed connection. All ``n**2``
    connections are severed, so over binary units the maximum is ``n**2``
    bits, one bit per connection; in general it is ``n · Σ log₂ k_a`` over
    the units a (see :meth:`max_possible_phi`).
    """

    def __init__(
        self, node_indices: tuple[int, ...], node_labels: NodeLabels | None = None
    ) -> None:
        node_indices = tuple(sorted(node_indices))
        matrix = np.ones([len(node_indices), len(node_indices)], dtype=int)
        matrix.flags.writeable = False
        _set(self, "node_indices", node_indices)
        _set(self, "node_labels", node_labels)
        _set(self, "_cut_matrix", matrix)
        _set(self, "_hash", None)

    def cuts_connections(self, a: tuple[int, ...], b: tuple[int, ...]) -> bool:
        if not a or not b or not self.node_indices:
            return False
        idx = set(self.node_indices)
        return not idx.isdisjoint(a) and not idx.isdisjoint(b)

    def num_connections_cut(self) -> int:
        n = len(self.node_indices)
        return n * n

    def relabel(
        self,
        node_indices: tuple[int, ...],
        node_labels: NodeLabels | None = None,
    ) -> TotalCut:
        """Return the total cut over the renamed nodes.

        See :meth:`EdgeCut.relabel`.
        """
        return TotalCut(
            self._relabeled_indices(node_indices),
            node_labels=self.node_labels if node_labels is None else node_labels,
        )

    def _concise(self) -> str:
        return "Total"


class DirectedSetPartition(EdgeCut):
    """A k-way set partition of nodes with per-part directional cuts.

    Stores both the explicit severance matrix (inherited from
    :class:`EdgeCut`) and the semantic set-partition structure
    (``set_partition``: which positions of ``node_indices`` group together;
    ``parts``: the corresponding node indices). Both are tuples of tuples.

    Notes
    -----
    As for :class:`EdgeCut`, the stored form has ascending ``node_indices``.
    When the indices are given in another order, the blocks of
    ``set_partition`` are rewritten to the new positions, each block
    ascending and the blocks ordered by their smallest member.
    """

    set_partition: tuple[tuple[int, ...], ...]
    parts: tuple[tuple[int, ...], ...]

    def __init__(
        self,
        node_indices: tuple[int, ...],
        cut_matrix: NDArray[np.int_],
        set_partition: Iterable[Iterable[int]],
        node_labels: NodeLabels | None = None,
    ) -> None:
        blocks = tuple(tuple(block) for block in set_partition)
        order = _ascending_order(tuple(node_indices))
        if order is not None:
            position = {old: new for new, old in enumerate(order)}
            blocks = tuple(
                sorted(tuple(sorted(position[i] for i in block)) for block in blocks)
            )
        super().__init__(node_indices, cut_matrix, node_labels)
        _set(self, "set_partition", blocks)
        _set(
            self,
            "parts",
            tuple(tuple(self.node_indices[i] for i in block) for block in blocks),
        )

    @property
    def num_parts(self) -> int:
        return len(self.set_partition)

    def _concise(self) -> str:
        if len(self.node_indices) > 16:
            return (
                f"{self.num_parts} parts ({len(self.node_indices)} units); "
                f"cut {self._severed()}"
            )
        if self.node_labels is not None:
            parts = map(self.node_labels.coerce_to_labels, self.parts)
        else:
            parts = (str(list(part)) for part in self.parts)
        # The blocks alone do not identify a directed partition: the parts'
        # directions decide which connections between them are severed.
        return (
            f"{self.num_parts} parts: "
            + "{"
            + ",".join("".join(str(x) for x in part) for part in parts)
            + "}; cut "
            + self._severed()
        )

    def relabel(
        self,
        node_indices: tuple[int, ...],
        node_labels: NodeLabels | None = None,
    ) -> DirectedSetPartition:
        """Return this partition with its nodes renamed.

        See :meth:`EdgeCut.relabel`. The blocks are carried to the renamed
        nodes along with the severed connections.
        """
        return DirectedSetPartition(
            self._relabeled_indices(node_indices),
            self._cut_matrix,
            set_partition=self.set_partition,
            node_labels=self.node_labels if node_labels is None else node_labels,
        )


@dataclass(order=True, frozen=True)
class Part:
    """One block of a :class:`JointPartition`.

    A block pairs a subset of mechanism nodes with a subset of purview nodes.

    Attributes
    ----------
    mechanism : tuple[int, ...]
        Nodes on the mechanism side of this block.
    purview : tuple[int, ...]
        Nodes on the purview side of this block.
    node_labels : NodeLabels or None
        Optional labels used when formatting the block.

    Examples
    --------
    For a φ computation on a 3-node system, a 2-block partition could be::

        mechanism:  A,C    B
                    ─── ✕ ───
          purview:   B    A,C
    """

    mechanism: tuple[int, ...]
    purview: tuple[int, ...]
    # Excluded from ordering to match __eq__/__hash__, which ignore labels.
    node_labels: NodeLabels | None = field(default=None, compare=False)

    def __hash__(self) -> int:
        return hash((self.mechanism, self.purview))

    def __eq__(self, other: object) -> bool:
        if not isinstance(other, Part):
            return NotImplemented
        return (self.mechanism == other.mechanism) and (self.purview == other.purview)

    def __repr__(self) -> str:
        m = fmt.fmt_nodes(self.mechanism, node_labels=self.node_labels)
        p = fmt.fmt_nodes(self.purview, node_labels=self.node_labels)
        return f"Part({m}/{p})"


class JointPartition(Displayable, Sequence[Part], _PartitionBase):
    """A joint partition of a (mechanism, purview) pair into k matched parts.

    Stores a sequence of :class:`Part` blocks. Each Part pairs a
    mechanism subset with a purview subset; the mechanism subsets across
    all Parts form a partition of the union mechanism, and likewise for
    the purview subsets. The two side-partitions are matched index-by-index.

    Corresponds to Θ(M,Z) in IIT 4.0 (Albantakis et al. 2023, Eq. 38). Subclasses
    :class:`JointBipartition` (k=2) and :class:`JointTripartition` (k=3)
    add semantic markers.
    """

    __slots__ = ["_mechanism", "_purview", "node_labels", "parts"]

    parts: tuple[Part, ...]
    node_labels: NodeLabels | None
    _mechanism: tuple[int, ...] | None
    _purview: tuple[int, ...] | None

    def __init__(self, *parts: Part, node_labels: NodeLabels | None = None) -> None:
        _set(self, "parts", parts)
        _set(self, "node_labels", node_labels)
        _set(self, "_mechanism", None)
        _set(self, "_purview", None)

    def __len__(self) -> int:
        return len(self.parts)

    def __bool__(self) -> bool:
        return len(self) > 0

    @overload
    def __getitem__(self, index: int) -> Part: ...
    @overload
    def __getitem__(self, index: slice) -> tuple[Part, ...]: ...
    def __getitem__(self, index: int | slice) -> Part | tuple[Part, ...]:
        return self.parts[index]

    def __eq__(self, other: object) -> bool:
        if not isinstance(other, JointPartition):
            return NotImplemented
        return self.parts == other.parts

    def __hash__(self) -> int:
        return hash(self.parts)

    def _concise(self) -> str:
        if not self.parts:
            return "(empty)"
        part_strs = [
            f"{fmt.fmt_nodes(p.mechanism, self.node_labels)}"
            f"/{fmt.fmt_nodes(p.purview, self.node_labels)}"
            for p in self.parts
        ]
        return " × ".join(part_strs)

    def _describe(self, verbosity: int) -> Description:  # noqa: ARG002
        return _partition_description(self, self._concise())

    @property
    def mechanism(self) -> tuple[int, ...]:
        if self._mechanism is None:
            _set(
                self,
                "_mechanism",
                tuple(chain.from_iterable(part.mechanism for part in self)),
            )
        return self._mechanism  # pyright: ignore[reportReturnType]  # set above

    @property
    def purview(self) -> tuple[int, ...]:
        if self._purview is None:
            # Sort because downstream callers index by sorted purview
            # (e.g., System.partitioned_repertoire pairs state with purview
            # in order); states are positional tuples, not mappings.
            _set(
                self,
                "_purview",
                tuple(sorted(chain.from_iterable(part.purview for part in self))),
            )
        return self._purview  # pyright: ignore[reportReturnType]  # set above

    @property
    def indices(self) -> tuple[int, ...]:
        return tuple(sorted(set(self.mechanism + self.purview)))

    def normalize(self) -> Self:
        """Return a copy with parts sorted into a canonical order."""
        return type(self)(*sorted(self), node_labels=self.node_labels)

    def cut_matrix(self, n: int) -> NDArray[np.int_]:
        cm = np.zeros((n, n), dtype=int)
        for part in self.parts:
            outside_part = tuple(set(self.purview) - set(part.purview))
            cm[np.ix_(part.mechanism, outside_part)] = 1
        return cm

    def removed_edges(self) -> frozenset[tuple[int, int]]:
        purview = set(self.purview)
        edges: set[tuple[int, int]] = set()
        for part in self.parts:
            outside = purview - set(part.purview)
            edges.update((m, o) for m in part.mechanism for o in outside)
        return frozenset(edges)

    def num_connections_cut(self) -> int:
        n_purview = len(set(self.purview))
        seen_mechs: set[int] = set()
        total = 0
        for part in self.parts:
            mechs = set(part.mechanism)
            if not seen_mechs.isdisjoint(mechs):
                # Overlapping mechanism blocks across parts: fall back to exact edge set.
                return len(self.removed_edges())
            seen_mechs.update(mechs)
            total += len(mechs) * (n_purview - len(set(part.purview)))
        return total

    def _severed_sources(self, direction: Direction | None) -> Iterable[tuple[int, int]]:
        # ``removed_edges`` lists each severed connection as (mechanism unit,
        # purview unit) whatever the direction. The unit at the earlier end,
        # whose states are noised, is the mechanism unit for effects and the
        # purview unit for causes.
        if direction is None:
            raise ValueError(
                "the maximum possible φ over a partition of a mechanism and "
                "purview depends on the causal direction when alphabet sizes "
                "are given; pass direction=Direction.CAUSE or Direction.EFFECT"
            )
        purview = set(self.purview)
        counts: dict[int, int] = {}
        for part in self.parts:
            outside = purview - set(part.purview)
            mechanism = set(part.mechanism)
            if direction == Direction.CAUSE:
                for unit in outside:
                    counts[unit] = counts.get(unit, 0) + len(mechanism)
            else:
                for unit in mechanism:
                    counts[unit] = counts.get(unit, 0) + len(outside)
        return counts.items()


class JointBipartition(JointPartition):
    """A :class:`JointPartition` with exactly two parts."""

    __slots__ = ()


class JointTripartition(JointPartition):
    """A :class:`JointPartition` with exactly three parts.

    Typically the "wedge" partition where the mechanism is strictly split
    across the first two parts.
    """

    __slots__ = ()
