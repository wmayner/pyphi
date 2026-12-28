"""Partitions of a system, and of a mechanism with its purview.

To measure irreducibility, IIT cuts some of the connections, replaces the
inputs they carried with independent noise, and asks how much difference that
makes. A partition says which connections are cut. The *minimum partition* is
the one that makes the least difference; results hold it as ``partition``.

Partitions of a system:

- :class:`DirectedSetPartition` divides the units into two or more parts and
  cuts the inputs, the outputs or both of each part. IIT 4.0 searches these
  (Albantakis et al. 2023, Eqs. 14-16).
- :class:`TotalCut` cuts every connection, including self-connections. Under
  IIT 4.0 it is the only partition of a single unit.
- :class:`DirectedBipartition` cuts the connections from one set of units to
  another. IIT 3.0 searches these.
- :class:`EdgeCut` cuts any set of connections, given as a matrix.
- :class:`NullCut` cuts nothing, and stands for an unpartitioned system.

Partitions of a mechanism and its purview:

- :class:`JointPartition` pairs each part of the mechanism with a part of the
  purview, and cuts it from the rest of the purview (Albantakis et al. 2023,
  Eq. 38).
- :class:`DirectedJointPartition` adds a direction, for actual causation
  (Albantakis et al. 2019, Eqs. 7 and 9).

All of them have the methods ``removed_edges()``, which lists the connections
that are cut, ``cut_matrix(n)``, which gives them as a matrix, and
``num_connections_cut()``. The functions that enumerate partitions are in
:mod:`pyphi.partition`.
"""

from __future__ import annotations

import math
from collections import defaultdict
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
    from pyphi.labels import UnitLabels

# Constructors of the partition classes write their fields through this,
# since assignment on an instance is refused (see :class:`Frozen`).
_set = object.__setattr__

_CUT_MARK = "✕"
_NO_CUT_MARK = "·"


def _cut_grid(partition: _PartitionBase) -> Table:
    """Return a labeled table of the connections that a partition cuts.

    Rows are the units that connections leave and columns the units they reach. A
    :class:`JointPartition` doesn't know whether its purview is a cause or an effect,
    so there the rows are the units of the mechanism and the columns those of the
    purview. A cell is ``✕`` if the connection is cut and ``·`` otherwise. At most 16
    rows and columns are shown.
    """
    from pyphi.core.tpm import _display

    if isinstance(partition, JointPartition):
        rows, columns = sorted(set(partition.mechanism)), partition.purview
        corner = "mechanism \\ purview"
    else:
        rows = columns = partition.indices
        corner = ""
    removed = partition.removed_edges()
    row_labels, column_labels = (
        [fmt.fmt_units((i,), partition.unit_labels) for i in units]
        for units in (rows, columns)
    )
    return _display.matrix_grid(
        row_labels,
        lambda r, c: _CUT_MARK if (rows[r], columns[c]) in removed else _NO_CUT_MARK,
        column_labels=column_labels,
        corner=corner,
    )


def _partition_description(partition: _PartitionBase, concise: str) -> Description:
    """Return the display card of a partition: its shorthand and its table of cuts.

    ``concise`` is the one-line shorthand, also used where a partition is shown
    inside another card.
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


def concise_partition(partition: _PartitionBase | None) -> str:
    """Return a one-line description of a partition.

    Parameters
    ----------
    partition : JointPartition, DirectedSetPartition or other partition, or None
        An instance of any partition class in this module.

    Returns
    -------
    str
        For example ``"A/∅ × ∅/B"`` for a partition of the mechanism A and the
        purview B. ``"none"`` if there is no partition, as in a result that needed
        none.
    """
    if not partition or partition.is_null:
        return "none"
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


def _ascending_order(unit_indices: tuple[int, ...]) -> list[int] | None:
    """Return the positions that sort ``unit_indices`` ascending.

    Returns
    -------
    list[int] or None
        ``order`` such that ``[unit_indices[k] for k in order]`` is
        ascending, or ``None`` when ``unit_indices`` is already ascending.
    """
    if all(a <= b for a, b in pairwise(unit_indices)):
        return None
    return sorted(range(len(unit_indices)), key=unit_indices.__getitem__)


class _PartitionBase(Frozen, ToPandasMixin):
    """The methods shared by all partitions.

    Subclasses implement :meth:`cut_matrix` and :attr:`indices`, from which the
    other methods are derived. Partitions are immutable: assigning to an
    attribute of one raises :class:`dataclasses.FrozenInstanceError`.
    """

    unit_labels: UnitLabels | None

    def _to_pandas(self):
        import pandas as pd

        indices = list(self.indices)
        n = (max(indices) + 1) if indices else 0
        matrix = self.cut_matrix(n)
        labels = [fmt.fmt_units((i,), self.unit_labels) for i in indices]
        sub = matrix[np.ix_(indices, indices)] if indices else matrix
        return pd.DataFrame(sub, index=pd.Index(labels), columns=pd.Index(labels))

    def _severed(self) -> str:
        """Return the connections that are cut, as ``AB→C | C→A``.

        Units that lose their connections to the same units are written together. If
        this takes more than 80 characters, only the number of connections is given.
        """
        targets: dict[int, list[int]] = defaultdict(list)
        for source, target in sorted(self.removed_edges()):
            targets[source].append(target)
        sources: dict[tuple[int, ...], list[int]] = defaultdict(list)
        for source, reached in targets.items():
            sources[tuple(reached)].append(source)
        text = " | ".join(
            f"{fmt.fmt_units(group, self.unit_labels)}"
            f"→{fmt.fmt_units(reached, self.unit_labels)}"
            for reached, group in sources.items()
        )
        return text if len(text) <= 80 else f"{self.num_connections_cut():,} connections"

    def _concise(self) -> str:
        """Return the one-line description; each subclass has its own."""
        raise NotImplementedError

    def __lt__(self, other: object) -> bool:
        """Order partitions by their :meth:`lex_key`.

        This fixed order is the one used to break ties between partitions
        (``PARTITION_LEX``). Partitions that cut the same connections have equal
        rank even if they are written differently and are not equal. To ask
        whether one partition cuts everything that another does, use
        :meth:`refines` or :meth:`coarsens`, not ``<``.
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
        """The indices of the units that are partitioned."""
        raise NotImplementedError

    def cut_matrix(self, n: int) -> NDArray[np.int_]:
        """Return the connections that are cut, as a matrix.

        Parameters
        ----------
        n : int
            The number of units in the substrate.

        Returns
        -------
        numpy.ndarray
            An ``n`` × ``n`` matrix. Entry ``[a, b]`` is 1 if the connection from
            unit ``a`` to unit ``b`` is cut, and 0 otherwise.
        """
        raise NotImplementedError

    @property
    def is_null(self) -> bool:
        """Whether this partition cuts no connections."""
        return False

    def apply_cut(self, cm: NDArray[np.int_]) -> NDArray[np.int_]:
        """Return a connectivity matrix without the connections that are cut.

        Parameters
        ----------
        cm : numpy.ndarray
            A connectivity matrix of the substrate.

        Returns
        -------
        numpy.ndarray
            A copy of ``cm`` in which the entries for those connections are 0.
        """
        inverse = np.logical_not(self.cut_matrix(cm.shape[0])).astype(int)
        return cm * inverse

    def cuts_connections(self, a: tuple[int, ...], b: tuple[int, ...]) -> bool:
        """Return whether any connection from one set of units to another is cut.

        Parameters
        ----------
        a : tuple[int, ...]
            The indices of the units that the connections leave.
        b : tuple[int, ...]
            The indices of the units that the connections reach.

        Returns
        -------
        bool
            True if at least one connection from ``a`` to ``b`` is cut.
        """
        if not a or not b:
            return False
        n = max(self.indices + a + b) + 1
        return bool(self.cut_matrix(n)[np.ix_(a, b)].any())

    def splits_mechanism(self, mechanism: tuple[int, ...]) -> bool:
        """Return whether any connection within a mechanism is cut.

        Parameters
        ----------
        mechanism : tuple[int, ...]
            The indices of the units in the mechanism.

        Returns
        -------
        bool
            True if a connection between two of its units, or from one of them
            to itself, is cut.
        """
        return self.cuts_connections(mechanism, mechanism)

    def all_cut_mechanisms(self) -> Iterator[tuple[int, ...]]:
        """Yield every mechanism in which a connection is cut.

        Every nonempty subset of :attr:`indices` is tested, so the time taken
        doubles with each unit.
        """
        for mechanism in utils.powerset(self.indices, nonempty=True):
            if self.splits_mechanism(mechanism):
                yield mechanism

    def lex_key(self) -> bytes:
        """Return a key that sorts partitions in a fixed order.

        Returns
        -------
        bytes
            The bytes of the cut matrix. Partitions of the same units that cut
            the same connections have the same key. It is empty for a partition
            that cuts nothing, which therefore comes first.
        """
        if self.is_null:
            return b""
        indices = self.indices
        if not indices:
            return b""
        return self.cut_matrix(max(indices) + 1).astype(np.uint8).tobytes()

    def removed_edges(self) -> frozenset[tuple[int, int]]:
        """Return the set of connections that are cut.

        Returns
        -------
        frozenset[tuple[int, int]]
            Pairs ``(a, b)`` of unit indices, for a connection from ``a`` to
            ``b``.
        """
        indices = self.indices
        if not indices:
            return frozenset()
        matrix = self.cut_matrix(max(indices) + 1)
        return frozenset((int(a), int(b)) for a, b in np.argwhere(matrix))

    def num_connections_cut(self) -> int:
        """Return the number of connections that are cut.

        Between binary units, φ is divided by this number when partitions are
        compared (Albantakis et al. 2023, Eqs. 23 and 43). For units with more
        states, see :meth:`max_possible_phi`.
        """
        return len(self.removed_edges())

    def _severed_sources(
        self,
        direction: Direction | None,  # noqa: ARG002
    ) -> Iterable[tuple[int, int]]:
        """Return how many connections are cut from each unit that they leave.

        Returns
        -------
        Iterable[tuple[int, int]]
            Pairs ``(unit, count)``. The unit is the one at the earlier end of
            the connections.
        """
        counts: dict[int, int] = {}
        for source, _ in self.removed_edges():
            counts[source] = counts.get(source, 0) + 1
        return counts.items()

    def max_possible_phi(
        self,
        alphabet_sizes: Sequence[int] | None = None,
        direction: Direction | None = None,
    ) -> int | float:
        """Return the capacity of the partition, the largest φ possible over it.

        φ is divided by this value when partitions are compared (Albantakis et
        al. 2023, Eqs. 23 and 43).

        Parameters
        ----------
        alphabet_sizes : Sequence[int], optional
            The number of states of each unit, indexed by unit index. By default
            every unit is taken to be binary.
        direction : Direction, optional
            The direction in which φ is evaluated. Needed for a partition of a
            mechanism and purview when ``alphabet_sizes`` is given, because the
            connections run from the mechanism to the purview for an effect and
            from the purview to the mechanism for a cause. Ignored by other
            partitions.

        Returns
        -------
        int or float
            The sum, over the connections that are cut, of log₂ of the number of
            states of the unit at the earlier end. Between binary units this is
            the number of connections cut, as an ``int``.

        Raises
        ------
        ValueError
            If ``direction`` is needed and not given.

        Notes
        -----
        Marshall et al. (2023) [1]_, Theorem 1, give the maximum over a directional
        partition of a system as the number of connections cut. Their proof
        (Appendix B) bounds φ by log₂ of the number of joint states of the units
        whose outputs are cut, which equals the number of those units only when
        they are binary. In general each connection contributes log₂ of the
        number of states of the unit it leaves. The bound is attained by a
        deterministic unit whose specified state follows from exactly one joint
        state of the inputs that are cut. The same argument applies to a
        mechanism and purview.

        References
        ----------
        .. [1] Marshall W, Grasso M, Mayner WGP, Zaeemzadeh A, Barbosa LS,
           Chastain E, Findlay G, Sasai S, Albantakis L, Tononi G (2023).
           System integrated information. Entropy 25(2): 334.
        """
        if alphabet_sizes is None:
            return self.num_connections_cut()
        return _summed_log2_alphabet(self._severed_sources(direction), alphabet_sizes)

    def normalization_factor(
        self,
        alphabet_sizes: Sequence[int] | None = None,
        direction: Direction | None = None,
    ) -> float:
        """Return the number by which φ is multiplied when partitions are compared.

        More φ can be lost over a partition that cuts more connections. So φ is divided
        by the largest value possible over the partition (Albantakis et al. 2023, Eqs.
        23 and 43).

        Parameters
        ----------
        alphabet_sizes, direction : optional
            The same as for :meth:`max_possible_phi`.

        Returns
        -------
        float
            1 divided by :meth:`max_possible_phi`, or 1 if nothing is cut.
        """
        maximum = self.max_possible_phi(alphabet_sizes, direction)
        return 1 / maximum if maximum else 1.0

    def refines(self, other: _PartitionBase) -> bool:
        """Return whether this partition cuts every connection that another cuts.

        Of two partitions, it is possible that neither refines the other, so
        this cannot be used to sort them. Use ``<`` for a fixed order.

        Parameters
        ----------
        other : JointPartition, DirectedSetPartition or other partition
            The partition to compare with.

        Returns
        -------
        bool
            True if it cuts the same connections as ``other``, or those and more.
        """
        return self.removed_edges() >= other.removed_edges()

    def coarsens(self, other: _PartitionBase) -> bool:
        """Return whether this partition cuts only connections that another cuts.

        Parameters
        ----------
        other : JointPartition, DirectedSetPartition or other partition
            The partition to compare with.

        Returns
        -------
        bool
            True if ``other`` :meth:`refines` this partition.
        """
        return other.refines(self)


class NullCut(Displayable, _PartitionBase):
    """A partition that cuts nothing.

    An unpartitioned :class:`~pyphi.system.System` has one as its ``partition``.

    Parameters
    ----------
    indices : tuple[int, ...]
        The indices of the units.
    unit_labels : UnitLabels, optional
        The labels to show for them.
    """

    _indices: tuple[int, ...]
    unit_labels: UnitLabels | None

    def __init__(
        self, indices: tuple[int, ...], unit_labels: UnitLabels | None = None
    ) -> None:
        _set(self, "_indices", indices)
        _set(self, "unit_labels", unit_labels)

    @property
    def is_null(self) -> bool:
        """True, since nothing is cut."""
        return True

    @property
    def indices(self) -> tuple[int, ...]:
        """The indices of the units."""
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
        """Return an empty set, since nothing is cut."""
        return frozenset()

    def num_connections_cut(self) -> int:
        """Return 0, since nothing is cut."""
        return 0

    def _concise(self) -> str:
        return f"NullCut({fmt.fmt_units(self.indices, self.unit_labels)})"

    def _describe(self, verbosity: int) -> Description:  # noqa: ARG002
        return _partition_description(self, self._concise())

    @cmp.sametype
    def __eq__(self, other: object) -> bool:
        # ``cmp.sametype`` guarantees that ``other`` has this class.
        return self.indices == other.indices  # pyright: ignore[reportAttributeAccessIssue]

    def __hash__(self) -> int:
        return hash(self.indices)


class DirectedBipartition(Displayable, _PartitionBase):
    """A partition that cuts the connections from one set of units to another.

    IIT 3.0 finds the minimum information partition of a system among these.

    Parameters
    ----------
    direction : Direction
        A direction to record and show with the partition. It does not change
        which connections are cut.
    from_units : tuple[int, ...]
        The indices of the units whose outputs to ``to_units`` are cut.
    to_units : tuple[int, ...]
        The indices of the units whose inputs from ``from_units`` are cut.
    unit_labels : UnitLabels, optional
        The labels to show for the units.
    """

    __slots__ = ("direction", "from_units", "to_units", "unit_labels")

    direction: Direction
    from_units: tuple[int, ...]
    to_units: tuple[int, ...]
    unit_labels: UnitLabels | None

    def __init__(
        self,
        direction: Direction,
        from_units: tuple[int, ...],
        to_units: tuple[int, ...],
        unit_labels: UnitLabels | None = None,
    ) -> None:
        _set(self, "direction", direction)
        _set(self, "from_units", from_units)
        _set(self, "to_units", to_units)
        _set(self, "unit_labels", unit_labels)

    @property
    def indices(self) -> tuple[int, ...]:
        """The indices of the units in ``from_units`` and ``to_units``, in order."""
        return tuple(sorted(set(self.from_units + self.to_units)))

    def cut_matrix(self, n: int) -> NDArray[np.int_]:
        """Return the connections that are cut, as a matrix.

        Parameters
        ----------
        n : int
            The number of units in the substrate.

        Returns
        -------
        numpy.ndarray
            An ``n`` × ``n`` matrix. Entry ``[a, b]`` is 1 if ``a`` is in
            ``from_units`` and ``b`` in ``to_units``, and 0 otherwise.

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
            n, self.from_units, self.to_units
        ).astype(np.int_)

    def cuts_connections(self, a: tuple[int, ...], b: tuple[int, ...]) -> bool:
        if not a or not b:
            return False
        return not set(a).isdisjoint(self.from_units) and not set(b).isdisjoint(
            self.to_units
        )

    def removed_edges(self) -> frozenset[tuple[int, int]]:
        """Return the set of connections from ``from_units`` to ``to_units``."""
        # relevant_connections sets cm[f, t] = 1 for f in from_units,
        # t in to_units (see connectivity.relevant_connections).
        return frozenset((f, t) for f in self.from_units for t in self.to_units)

    def num_connections_cut(self) -> int:
        """Return the number of connections from ``from_units`` to ``to_units``."""
        return len(set(self.from_units)) * len(set(self.to_units))

    def _severed_sources(
        self,
        direction: Direction | None,  # noqa: ARG002
    ) -> Iterable[tuple[int, int]]:
        targets = len(set(self.to_units))
        return [(source, targets) for source in set(self.from_units)]

    @cmp.sametype
    def __eq__(self, other: object) -> bool:
        return (
            # ``cmp.sametype`` guarantees that ``other`` has this class.
            self.direction == other.direction  # pyright: ignore[reportAttributeAccessIssue]
            and self.from_units == other.from_units  # pyright: ignore[reportAttributeAccessIssue]
            and self.to_units == other.to_units  # pyright: ignore[reportAttributeAccessIssue]
        )

    def __hash__(self) -> int:
        return hash((self.direction, self.from_units, self.to_units))

    def __len__(self) -> int:
        return 2

    def _concise(self) -> str:
        # The arrow points the way that the connections it cuts run.
        return (
            f"{type(self).__name__} ({self.direction.name.lower()}) "
            f"{fmt.fmt_units(self.from_units, self.unit_labels)} ━━/ /━━▶ "
            f"{fmt.fmt_units(self.to_units, self.unit_labels)}"
        )

    def _describe(self, verbosity: int) -> Description:  # noqa: ARG002
        return _partition_description(self, self._concise())


class DirectedJointPartition(Displayable, _PartitionBase):
    """A partition of an occurrence and its candidate cause or effect.

    Actual causation finds the minimum information partition of an occurrence
    among these (Albantakis et al. 2019, Eqs. 7 and 9). The direction fixes which
    way the connections run: from the purview to the mechanism for a cause, and
    from the mechanism to the purview for an effect.

    Parameters
    ----------
    direction : Direction
        ``Direction.CAUSE`` or ``Direction.EFFECT``.
    partition : JointPartition
        The parts of the mechanism, each paired with a part of the purview.
    unit_labels : UnitLabels, optional
        The labels to show for the units.
    """

    direction: Direction
    partition: JointPartition
    unit_labels: UnitLabels | None

    def __init__(
        self,
        direction: Direction,
        partition: JointPartition,
        unit_labels: UnitLabels | None = None,
    ) -> None:
        _set(self, "direction", direction)
        _set(self, "partition", partition)
        _set(self, "unit_labels", unit_labels)

    @property
    def indices(self) -> tuple[int, ...]:
        """The indices of all units in the mechanism or the purview, in order."""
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
        """Return the set of connections that are cut.

        Returns
        -------
        frozenset[tuple[int, int]]
            Pairs ``(a, b)`` of unit indices, for a connection from ``a`` to
            ``b`` in the partition's direction.
        """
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
        return f"cut {self._severed()} ({self.direction.name.lower()})"

    def _describe(self, verbosity: int) -> Description:  # noqa: ARG002
        return _partition_description(self, self._concise())


class EdgeCut(Displayable, _PartitionBase):
    """A partition that cuts any given set of connections.

    Parameters
    ----------
    unit_indices : tuple[int, ...]
        The indices of the units.
    cut_matrix : numpy.ndarray
        A square matrix with a row and a column for each unit, in the order of
        ``unit_indices``. Entry ``[i, j]`` is 1 if the connection from
        ``unit_indices[i]`` to ``unit_indices[j]`` is cut, and 0 otherwise.
    unit_labels : UnitLabels, optional
        The labels to show for the units.

    Notes
    -----
    The units are stored in ascending order, with the rows and columns of the
    matrix rearranged to match. Two descriptions of the same cuts are therefore
    equal, whatever order they were given in.
    """

    unit_indices: tuple[int, ...]
    _cut_matrix: NDArray[np.int_]
    unit_labels: UnitLabels | None
    _hash: int | None

    def __init__(
        self,
        unit_indices: tuple[int, ...],
        cut_matrix: NDArray[np.int_],
        unit_labels: UnitLabels | None = None,
    ) -> None:
        unit_indices = tuple(unit_indices)
        matrix = np.array(cut_matrix)
        order = _ascending_order(unit_indices)
        if order is not None:
            unit_indices = tuple(unit_indices[k] for k in order)
            matrix = matrix[np.ix_(order, order)]
        matrix.flags.writeable = False
        _set(self, "unit_indices", unit_indices)
        _set(self, "_cut_matrix", matrix)
        _set(self, "unit_labels", unit_labels)
        _set(self, "_hash", None)

    def __setstate__(self, state: Any) -> None:
        super().__setstate__(state)
        # An unpickled array is writeable; restore the read-only flag.
        self._cut_matrix.flags.writeable = False
        _set(self, "_hash", None)

    def relabel(
        self,
        unit_indices: tuple[int, ...],
        unit_labels: UnitLabels | None = None,
    ) -> EdgeCut:
        """Return this partition with its units renumbered.

        Parameters
        ----------
        unit_indices : tuple[int, ...]
            The new index of each unit, in the order of the ``unit_indices`` of
            this partition.
        unit_labels : UnitLabels, optional
            The labels to use with the new indices. By default the current ones
            are kept.

        Returns
        -------
        EdgeCut
            A partition that cuts the same connections between the renumbered
            units.

        Raises
        ------
        ValueError
            If ``unit_indices`` does not have one entry for each unit.
        """
        return EdgeCut(
            self._relabeled_indices(unit_indices),
            self._cut_matrix,
            unit_labels=self.unit_labels if unit_labels is None else unit_labels,
        )

    def _relabeled_indices(self, unit_indices: tuple[int, ...]) -> tuple[int, ...]:
        if len(unit_indices) != len(self.unit_indices):
            raise ValueError(
                f"expected one new index for each of the {len(self.unit_indices)} "
                f"units, got {len(unit_indices)}"
            )
        return tuple(unit_indices)

    def _severed_sources(
        self,
        direction: Direction | None,  # noqa: ARG002
    ) -> Iterable[tuple[int, int]]:
        # Row ``i`` of the matrix lists the connections leaving
        # ``unit_indices[i]``.
        return [
            (unit, int(count))
            for unit, count in zip(
                self.unit_indices, self._cut_matrix.sum(axis=1), strict=True
            )
            if count
        ]

    @property
    def indices(self) -> tuple[int, ...]:
        """The indices of the units, in ascending order."""
        return self.unit_indices

    def cut_matrix(self, n: int) -> NDArray[np.int_]:
        cm = np.zeros([n, n], dtype=int)
        cm[np.ix_(self.unit_indices, self.unit_indices)] = self._cut_matrix
        return cm

    def cuts_connections(self, a: tuple[int, ...], b: tuple[int, ...]) -> bool:
        idx = self.unit_indices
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
        idx = self.unit_indices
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
        """Return the set of connections that are cut.

        Returns
        -------
        frozenset[tuple[int, int]]
            Pairs ``(a, b)`` of unit indices, for a connection from ``a`` to
            ``b``.
        """
        idx = self.unit_indices
        return frozenset((idx[i], idx[j]) for i, j in np.argwhere(self._cut_matrix))

    def num_connections_cut(self) -> int:
        """Return the number of connections that are cut."""
        return int(np.count_nonzero(self._cut_matrix))

    @cmp.sametype
    def __eq__(self, other: object) -> bool:
        return (
            # ``cmp.sametype`` guarantees that ``other`` has this class.
            self.unit_indices == other.unit_indices  # pyright: ignore[reportAttributeAccessIssue]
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
                (self.unit_indices, utils.np_hash(self._cut_matrix.astype(bool)))
            )
            _set(self, "_hash", cached)
        return cached

    def _concise(self) -> str:
        return f"EdgeCut ({self._severed()})"

    def _describe(self, verbosity: int) -> Description:  # noqa: ARG002
        return _partition_description(self, self._concise())


class TotalCut(EdgeCut):
    """The partition that cuts every connection, including self-connections.

    Under IIT 4.0 it is the only partition of a single unit. Larger systems are
    divided by a :class:`DirectedSetPartition`, which never cuts a unit from
    itself; ``config.formalism.iit.system_partition_include_total`` adds the total
    partition to those.

    Parameters
    ----------
    unit_indices : tuple[int, ...]
        The indices of the units.
    unit_labels : UnitLabels, optional
        The labels to show for the units.
    """

    def __init__(
        self, unit_indices: tuple[int, ...], unit_labels: UnitLabels | None = None
    ) -> None:
        unit_indices = tuple(sorted(unit_indices))
        matrix = np.ones([len(unit_indices), len(unit_indices)], dtype=int)
        matrix.flags.writeable = False
        _set(self, "unit_indices", unit_indices)
        _set(self, "unit_labels", unit_labels)
        _set(self, "_cut_matrix", matrix)
        _set(self, "_hash", None)

    def cuts_connections(self, a: tuple[int, ...], b: tuple[int, ...]) -> bool:
        if not a or not b or not self.unit_indices:
            return False
        idx = set(self.unit_indices)
        return not idx.isdisjoint(a) and not idx.isdisjoint(b)

    def num_connections_cut(self) -> int:
        """Return the square of the number of units, since every connection is cut."""
        n = len(self.unit_indices)
        return n * n

    def relabel(
        self,
        unit_indices: tuple[int, ...],
        unit_labels: UnitLabels | None = None,
    ) -> TotalCut:
        """Return the total partition of the renumbered units.

        Parameters
        ----------
        unit_indices : tuple[int, ...]
            The new index of each unit, in the order of the ``unit_indices`` of
            this partition.
        unit_labels : UnitLabels, optional
            The labels to use with the new indices. By default the current ones
            are kept.

        Returns
        -------
        TotalCut
            The partition that cuts every connection among those units.
        """
        return TotalCut(
            self._relabeled_indices(unit_indices),
            unit_labels=self.unit_labels if unit_labels is None else unit_labels,
        )

    def _concise(self) -> str:
        return "Total"


class DirectedSetPartition(EdgeCut):
    """A division of a system into parts, each with its inputs or outputs cut.

    IIT 4.0 finds the minimum partition of a system among these. The units are
    divided into two or more parts, and each part has its inputs from the other
    parts, its outputs to them, or both cut (Albantakis et al. 2023, Eqs. 14-16).

    Attributes
    ----------
    parts : tuple[tuple[int, ...], ...]
        The indices of the units in each part.
    unit_indices : tuple[int, ...]
        The indices of all the units, in ascending order.
    set_partition : tuple[tuple[int, ...], ...]
        The parts as positions in ``unit_indices`` instead of unit indices.

    Notes
    -----
    The parts alone do not identify the partition, because the same parts can be
    cut in different directions. The direction of each part is not stored; use
    :meth:`~EdgeCut.removed_edges` or ``cut_matrix(n)`` for the connections that are cut.
    """

    set_partition: tuple[tuple[int, ...], ...]
    parts: tuple[tuple[int, ...], ...]

    def __init__(
        self,
        unit_indices: tuple[int, ...],
        cut_matrix: NDArray[np.int_],
        set_partition: Iterable[Iterable[int]],
        unit_labels: UnitLabels | None = None,
    ) -> None:
        blocks = tuple(tuple(block) for block in set_partition)
        order = _ascending_order(tuple(unit_indices))
        if order is not None:
            position = {old: new for new, old in enumerate(order)}
            blocks = tuple(
                sorted(tuple(sorted(position[i] for i in block)) for block in blocks)
            )
        super().__init__(unit_indices, cut_matrix, unit_labels)
        _set(self, "set_partition", blocks)
        _set(
            self,
            "parts",
            tuple(tuple(self.unit_indices[i] for i in block) for block in blocks),
        )

    @property
    def num_parts(self) -> int:
        """The number of parts."""
        return len(self.set_partition)

    def _concise(self) -> str:
        if len(self.unit_indices) > 16:
            return (
                f"{self.num_parts} parts ({len(self.unit_indices)} units); "
                f"cut {self._severed()}"
            )
        # The blocks alone do not identify a directed partition: the parts'
        # directions decide which connections between them are severed.
        parts = fmt.fmt_groups(self.parts, self.unit_labels)
        return f"{self.num_parts} parts: {parts}; cut {self._severed()}"

    def relabel(
        self,
        unit_indices: tuple[int, ...],
        unit_labels: UnitLabels | None = None,
    ) -> DirectedSetPartition:
        """Return this partition with its units renumbered.

        Parameters
        ----------
        unit_indices : tuple[int, ...]
            The new index of each unit, in the order of the ``unit_indices`` of
            this partition.
        unit_labels : UnitLabels, optional
            The labels to use with the new indices. By default the current ones
            are kept.

        Returns
        -------
        DirectedSetPartition
            A partition with the same parts and cuts among the renumbered units.
        """
        return DirectedSetPartition(
            self._relabeled_indices(unit_indices),
            self._cut_matrix,
            set_partition=self.set_partition,
            unit_labels=self.unit_labels if unit_labels is None else unit_labels,
        )


@dataclass(order=True, frozen=True)
class Part:
    """One part of a :class:`JointPartition`.

    It pairs some of the mechanism's units with some of the purview's units.
    After the partition, those mechanism units are connected only to those
    purview units. Either side can be empty.

    Parameters
    ----------
    mechanism : tuple[int, ...]
        The indices of the mechanism units in this part.
    purview : tuple[int, ...]
        The indices of the purview units in this part.
    unit_labels : UnitLabels, optional
        The labels to show for the units.
    """

    mechanism: tuple[int, ...]
    purview: tuple[int, ...]
    # Excluded from ordering to match __eq__/__hash__, which ignore labels.
    unit_labels: UnitLabels | None = field(default=None, compare=False)

    def __hash__(self) -> int:
        return hash((self.mechanism, self.purview))

    def __eq__(self, other: object) -> bool:
        if not isinstance(other, Part):
            return NotImplemented
        return (self.mechanism == other.mechanism) and (self.purview == other.purview)

    def __repr__(self) -> str:
        m = fmt.fmt_units(self.mechanism, self.unit_labels)
        p = fmt.fmt_units(self.purview, self.unit_labels)
        return f"Part({m}/{p})"


class JointPartition(Displayable, Sequence[Part], _PartitionBase):
    """A partition of a mechanism together with its purview.

    Each :class:`Part` pairs some of the mechanism's units with some of the
    purview's units, and the connections between units in different parts are
    cut (Albantakis et al. 2023, Eq. 38). The minimum partition of a mechanism
    over a purview, as in ``distinction.cause.partition``, is one of these.
    Indexing and iteration give the parts.

    In text, each part is shown as its mechanism units, a slash and its purview
    units. For example, ``AC/B × B/AC`` leaves A and C connected only to B, and B
    only to A and C.

    Parameters
    ----------
    *parts : Part
        The parts. Every unit of the mechanism, and every unit of the purview,
        is in exactly one of them.
    unit_labels : UnitLabels, optional
        The labels to show for the units.

    Attributes
    ----------
    parts : tuple[Part, ...]
        The parts, in the order given.

    Notes
    -----
    A partition of this class does not record whether the purview is a cause or
    an effect. :meth:`cut_matrix`, :meth:`removed_edges` and
    ``cuts_connections()`` describe every connection as running from the
    mechanism to the purview.

    Two partitions are equal if they have the same parts, in any order.
    """

    __slots__ = ["_mechanism", "_purview", "parts", "unit_labels"]

    parts: tuple[Part, ...]
    unit_labels: UnitLabels | None
    _mechanism: tuple[int, ...] | None
    _purview: tuple[int, ...] | None

    def __init__(self, *parts: Part, unit_labels: UnitLabels | None = None) -> None:
        _set(self, "parts", parts)
        _set(self, "unit_labels", unit_labels)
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
        return self.parts == other.parts or sorted(self.parts) == sorted(other.parts)

    def __hash__(self) -> int:
        return hash(tuple(sorted(self.parts)))

    def _concise(self) -> str:
        if not self.parts:
            return "(empty)"
        part_strs = [
            f"{fmt.fmt_units(p.mechanism, self.unit_labels)}"
            f"/{fmt.fmt_units(p.purview, self.unit_labels)}"
            for p in self.parts
        ]
        return " × ".join(part_strs)

    def _describe(self, verbosity: int) -> Description:  # noqa: ARG002
        return _partition_description(self, self._concise())

    @property
    def mechanism(self) -> tuple[int, ...]:
        """The indices of the units in the mechanism, in the order of the parts."""
        if self._mechanism is None:
            _set(
                self,
                "_mechanism",
                tuple(chain.from_iterable(part.mechanism for part in self)),
            )
        return self._mechanism  # pyright: ignore[reportReturnType]  # set above

    @property
    def purview(self) -> tuple[int, ...]:
        """The indices of the units in the purview, in ascending order."""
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
        """The indices of all units in the mechanism or the purview, in order."""
        return tuple(sorted(set(self.mechanism + self.purview)))

    def normalize(self) -> Self:
        """Return the same partition with its parts in a fixed order."""
        return type(self)(*sorted(self), unit_labels=self.unit_labels)

    def cut_matrix(self, n: int) -> NDArray[np.int_]:
        """Return the connections that are cut, as a matrix.

        Parameters
        ----------
        n : int
            The number of units in the substrate.

        Returns
        -------
        numpy.ndarray
            An ``n`` × ``n`` matrix. Entry ``[a, b]`` is 1 if the mechanism unit
            ``a`` and the purview unit ``b`` are in different parts, and 0
            otherwise.
        """
        cm = np.zeros((n, n), dtype=int)
        for part in self.parts:
            outside_part = tuple(set(self.purview) - set(part.purview))
            cm[np.ix_(part.mechanism, outside_part)] = 1
        return cm

    def removed_edges(self) -> frozenset[tuple[int, int]]:
        """Return the set of connections that are cut.

        Returns
        -------
        frozenset[tuple[int, int]]
            Pairs ``(a, b)`` of a mechanism unit ``a`` and a purview unit ``b``
            in different parts.
        """
        purview = set(self.purview)
        edges: set[tuple[int, int]] = set()
        for part in self.parts:
            outside = purview - set(part.purview)
            edges.update((m, o) for m in part.mechanism for o in outside)
        return frozenset(edges)

    def num_connections_cut(self) -> int:
        """Return the number of connections that are cut."""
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
    """A :class:`JointPartition` with exactly two parts.

    IIT 3.0 finds the minimum information partition of a mechanism among these.
    """

    __slots__ = ()


class JointTripartition(JointPartition):
    """A :class:`JointPartition` with exactly three parts.

    It is used by the ``"WEDGE_TRIPARTITION"`` scheme (see
    :func:`~pyphi.partition.wedge_tripartitions`). Two of the parts divide the
    mechanism, and the other can hold purview units that are cut from all of it.
    A part can be empty.
    """

    __slots__ = ()


type SystemPartition = DirectedBipartition | DirectedJointPartition | EdgeCut | NullCut
"""A partition of a system or a transition, or a :class:`NullCut` if it has none."""
