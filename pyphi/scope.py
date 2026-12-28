"""Limits on which mechanisms and purviews an analysis considers.

A complete cause-effect structure takes every mechanism and every purview into
account, which is not feasible for large systems. A :class:`CESScope` limits
both. Pass it as ``scope=`` to :func:`pyphi.analyze`, ``system.ces()``,
``system.distinctions()``, :func:`pyphi.estimate_analysis` or a campaign.

A scope changes what the result means:

- φₛ, the minimum partition of the system and the state it specifies stay the
  same.
- Distinctions of mechanisms outside the scope are missing, and so are their
  relations, so Φ covers only part of the structure.
- If purviews are limited, each distinction uses the best of the allowed
  purviews. Its purviews and its φ_d can differ from those in the complete
  structure.

``ces.scope`` records the limits. ``ces.big_phi_is_lower_bound`` tells whether
the Φ of the partial structure is certain not to exceed that of the complete
one.
"""

from __future__ import annotations

import itertools
from collections.abc import Iterable
from collections.abc import Iterator
from collections.abc import Mapping
from dataclasses import dataclass
from dataclasses import field
from dataclasses import fields
from typing import Any
from typing import cast

from pyphi import connectivity as _connectivity
from pyphi import utils
from pyphi._units import as_integer
from pyphi.direction import Direction

__all__ = [
    "AxisScope",
    "CESScope",
    "enumerate_scoped_mechanisms",
    "enumerate_scoped_mechanisms_from_cm",
    "resolve_scope",
]


def _check_dict_keys(data: Mapping[str, Any], cls: type, where: str) -> None:
    """Reject anything but a mapping from the names of the fields of a class."""
    known = [f.name for f in fields(cls)]
    if not isinstance(data, Mapping):
        raise ValueError(f"{where} must be a dictionary with keys from {known}")
    unknown = sorted(set(data) - set(known))
    if unknown:
        raise ValueError(f"unknown {where} key(s) {unknown}; expected any of {known}")


@dataclass(frozen=True)
class AxisScope:
    """A limit on mechanisms, or on cause or effect purviews, for :class:`CESScope`.

    A set of units is allowed if it meets every limit given. By default all sets
    are allowed. Units can be given as labels or as indices.

    Parameters
    ----------
    explicit : tuple[tuple[int or str, ...], ...], optional
        Allow only these sets of units. Cannot be combined with the other limits.
    min_order : int, optional
        The smallest number of units in a set.
    max_order : int, optional
        The largest number of units in a set.
    containing : tuple[int or str, ...], optional
        Units that every set must include.
    within : tuple[int or str, ...], optional
        Units that a set may include. Sets with any other unit are left out.

    Raises
    ------
    TypeError
        If a number of units is not an integer.
    ValueError
        If ``explicit`` is combined with another limit, or if a number of units is
        below 1.
    """

    explicit: tuple[tuple[int | str, ...], ...] | None = None
    min_order: int | None = None
    max_order: int | None = None
    containing: tuple[int | str, ...] | None = None
    within: tuple[int | str, ...] | None = None

    def __post_init__(self) -> None:
        others = (self.min_order, self.max_order, self.containing, self.within)
        if self.explicit is not None and any(o is not None for o in others):
            raise ValueError(
                "explicit is exclusive: an explicit list is the axis and "
                "cannot combine with other constraint fields"
            )
        for name in ("min_order", "max_order"):
            if (order := getattr(self, name)) is not None:
                object.__setattr__(self, name, as_integer(name, order, minimum=1))

    @classmethod
    def from_dict(
        cls, data: Mapping[str, Any] | None, *, where: str = "axis scope"
    ) -> AxisScope:
        """Return the limit described by a dictionary, such as one read from JSON.

        Parameters
        ----------
        data : Mapping or None
            The values of the fields, by name. Fields that are missing set no limit.
        where : str, optional
            What to call the dictionary in error messages.

        Raises
        ------
        ValueError
            If ``data`` is not a dictionary, or if a key is not the name of a field.
        """
        if data is None:
            return cls()
        _check_dict_keys(data, cls, where)
        return cls(
            explicit=(
                None
                if data.get("explicit") is None
                else tuple(tuple(e) for e in data["explicit"])
            ),
            min_order=data.get("min_order"),
            max_order=data.get("max_order"),
            containing=(
                None if data.get("containing") is None else tuple(data["containing"])
            ),
            within=None if data.get("within") is None else tuple(data["within"]),
        )

    @property
    def unconstrained(self) -> bool:
        """Whether every set of units is allowed."""
        return (
            self.explicit is None
            and self.min_order is None
            and self.max_order is None
            and self.containing is None
            and self.within is None
        )

    def admits(self, units: tuple[int, ...]) -> bool:
        """Whether a set of units is allowed.

        Parameters
        ----------
        units : tuple[int, ...]
            The indices of the units. The limit must also be given as indices;
            :func:`resolve_scope` converts labels.
        """
        if self.explicit is not None:
            return tuple(sorted(units)) in {tuple(sorted(e)) for e in self.explicit}
        if self.min_order is not None and len(units) < self.min_order:
            return False
        if self.max_order is not None and len(units) > self.max_order:
            return False
        if self.containing is not None and not set(self.containing) <= set(units):
            return False
        return self.within is None or set(units) <= set(self.within)

    def _purviews(
        self, units: tuple[int, ...], connected: Iterable[int]
    ) -> Iterator[tuple[int, ...]]:
        """Yield the allowed purviews that can have the largest φ.

        A unit that has no connection with the mechanism never increases φ. So it is
        included only if every purview must contain it, or if the purview would be too
        small without it.

        Parameters
        ----------
        units : tuple[int, ...]
            The units of the system.
        connected : Iterable[int]
            Those of them that are connected with the mechanism.
        """
        if self.explicit is not None:
            explicit = cast(tuple[tuple[int, ...], ...], self.explicit)
            yield from utils.explicit_subsets(units, explicit)
            return
        allowed = set(units)
        if self.within is not None:
            allowed &= set(self.within)
        required = set(cast(tuple[int, ...], self.containing or ()))
        if not required <= allowed:
            return
        others = sorted(allowed - required)
        connected = sorted(set(connected).intersection(others))
        largest = len(allowed)
        if self.max_order is not None:
            largest = min(largest, self.max_order)
        for size in range(max(1, len(required), self.min_order or 1), largest + 1):
            optional = others if size == self.min_order else connected
            for chosen in itertools.combinations(optional, size - len(required)):
                yield tuple(sorted((*required, *chosen))) if required else chosen

    def potential_purviews(
        self, system: Any, direction: Direction, mechanism: tuple[int, ...]
    ) -> tuple[tuple[int, ...], ...]:
        """Return the allowed purviews that can be a mechanism's cause or effect.

        A purview is left out if the connections make φ zero over it. It is also left
        out if it has a unit without a connection to the mechanism and is still allowed
        without this unit, because φ is then at least as large.

        Parameters
        ----------
        system : System
            The system.
        direction : Direction
            Whether to return cause or effect purviews.
        mechanism : tuple[int, ...]
            The unit indices of the mechanism.

        Returns
        -------
        tuple[tuple[int, ...], ...]
            The unit indices of each purview.
        """
        if self.unconstrained:
            return system.potential_purviews(direction, mechanism)
        units = system.unit_indices
        connected = _connectivity.reachable_units(system.cm, direction, mechanism, units)
        return system.potential_purviews(
            direction, mechanism, purviews=tuple(self._purviews(units, connected))
        )


@dataclass(frozen=True)
class CESScope:
    """The mechanisms and purviews to consider in a cause-effect structure.

    :meth:`up_to_order` is enough for most uses: it limits the number of units in a
    mechanism and, optionally, in a purview. Pass the scope as ``scope=`` to
    ``system.ces()`` or :func:`pyphi.analyze`.

    Φ then covers only the distinctions of the mechanisms in the scope and the
    relations among them. φₛ does not change. Check ``ces.big_phi_is_lower_bound``
    before you use this Φ as a lower bound on that of the complete structure.

    Parameters
    ----------
    mechanisms : AxisScope, optional
        The mechanisms to consider. All of them by default.
    cause_purviews : AxisScope, optional
        The cause purviews to consider for each mechanism. All by default.
    effect_purviews : AxisScope, optional
        The effect purviews to consider for each mechanism. All by default.
    max_purview_order_by_mechanism_order : tuple[tuple[int, int], ...], optional
        A further limit on purviews that depends on the size of the mechanism, as
        pairs of the number of units in the mechanism and the largest number of
        units in its purviews. Sizes that are not listed have no further limit.

    Raises
    ------
    TypeError
        If a limit is not an :class:`AxisScope`, or if
        ``max_purview_order_by_mechanism_order`` is not made of pairs of integers.
    ValueError
        If ``max_purview_order_by_mechanism_order`` lists a mechanism size twice or
        has a number below 1.

    Examples
    --------
    >>> from pyphi import AxisScope, CESScope, examples
    >>> system = examples.grid3_system()
    >>> complete = system.ces()
    >>> partial = system.ces(scope=CESScope.up_to_order(2))
    >>> len(complete.distinctions), len(partial.distinctions)
    (7, 6)
    >>> partial.sia.phi == complete.sia.phi
    True
    >>> partial.big_phi < complete.big_phi, partial.big_phi_is_lower_bound
    (True, True)

    Consider only mechanisms of at most two units that include unit A:

    >>> scope = CESScope(mechanisms=AxisScope(containing=("A",), max_order=2))
    >>> system.ces(scope=scope).distinctions.mechanisms
    ((0,), (0, 1), (0, 2))
    """

    mechanisms: AxisScope = field(default_factory=AxisScope)
    cause_purviews: AxisScope = field(default_factory=AxisScope)
    effect_purviews: AxisScope = field(default_factory=AxisScope)
    max_purview_order_by_mechanism_order: tuple[tuple[int, int], ...] | None = None

    def __post_init__(self) -> None:
        for name in ("mechanisms", "cause_purviews", "effect_purviews"):
            if not isinstance(limit := getattr(self, name), AxisScope):
                raise TypeError(
                    f"{name} must be an AxisScope, such as AxisScope(max_order=2); "
                    f"got {limit!r}"
                )
        table = self.max_purview_order_by_mechanism_order
        if table is None:
            return
        name = "max_purview_order_by_mechanism_order"
        if isinstance(table, Mapping):
            raise TypeError(f"{name} must be pairs, such as ((1, 2), (2, 3))")
        table = tuple(
            (as_integer(name, m, minimum=1), as_integer(name, p, minimum=1))
            for m, p in table
        )
        if len(dict(table)) != len(table):
            raise ValueError(f"{name} has more than one entry for a mechanism size")
        object.__setattr__(self, name, table)

    @classmethod
    def from_dict(cls, data: Mapping[str, Any] | None) -> CESScope:
        """Return the scope described by a dictionary, such as one read from JSON.

        ``dataclasses.asdict(scope)`` gives a dictionary in this form.

        Parameters
        ----------
        data : Mapping or None
            The values of the fields, by name. Fields that are missing set no limit.

        Raises
        ------
        ValueError
            If ``data`` is not a dictionary, or if a key is not the name of a field.
        """
        if data is None:
            return cls()
        _check_dict_keys(data, cls, "scope")
        return cls(
            mechanisms=AxisScope.from_dict(
                data.get("mechanisms"), where="scope['mechanisms']"
            ),
            cause_purviews=AxisScope.from_dict(
                data.get("cause_purviews"), where="scope['cause_purviews']"
            ),
            effect_purviews=AxisScope.from_dict(
                data.get("effect_purviews"), where="scope['effect_purviews']"
            ),
            max_purview_order_by_mechanism_order=data.get(
                "max_purview_order_by_mechanism_order"
            ),
        )

    @classmethod
    def up_to_order(
        cls,
        max_mechanism_order: int,
        *,
        max_purview_order: int | None = None,
        min_mechanism_order: int | None = None,
    ) -> CESScope:
        """Return a scope of the mechanisms with at most a given number of units.

        Parameters
        ----------
        max_mechanism_order : int
            The largest number of units in a mechanism.
        max_purview_order : int, optional
            The largest number of units in a cause or effect purview. By default,
            purviews are not limited, which is necessary for Φ to be a lower bound on
            that of the complete structure.
        min_mechanism_order : int, optional
            The smallest number of units in a mechanism.

        Raises
        ------
        TypeError
            If a number is not an integer.
        ValueError
            If a number is below 1, or the smallest mechanism size exceeds the
            largest.
        """
        if min_mechanism_order is not None and min_mechanism_order > max_mechanism_order:
            raise ValueError(
                f"min_mechanism_order must be at most {max_mechanism_order}; "
                f"got {min_mechanism_order!r}"
            )
        purview_axis = (
            AxisScope()
            if max_purview_order is None
            else AxisScope(max_order=max_purview_order)
        )
        return cls(
            mechanisms=AxisScope(
                min_order=min_mechanism_order, max_order=max_mechanism_order
            ),
            cause_purviews=purview_axis,
            effect_purviews=purview_axis,
        )

    @property
    def is_unconstrained(self) -> bool:
        """Whether the scope allows every mechanism and every purview."""
        return (
            self.mechanisms.unconstrained
            and self.cause_purviews.unconstrained
            and self.effect_purviews.unconstrained
            and self.max_purview_order_by_mechanism_order is None
        )

    @property
    def purviews_unconstrained(self) -> bool:
        """Whether the scope allows every cause and effect purview.

        If so, each mechanism in the scope has the same candidate causes and effects
        as in a complete analysis. The choice among tied ones can still depend on
        which other mechanisms are in the scope.
        """
        return (
            self.cause_purviews.unconstrained
            and self.effect_purviews.unconstrained
            and self.max_purview_order_by_mechanism_order is None
        )

    def summary(self) -> str:
        """Return a short description of the scope, such as ``"|M| ≤ 2"``.

        M stands for the mechanism and Z for the purview.
        """
        parts: list[str] = []

        def _fmt_axis(name: str, axis: AxisScope) -> str | None:
            if axis.unconstrained:
                return None
            if axis.explicit is not None:
                return f"{len(axis.explicit)} explicit {name}"
            bits: list[str] = []
            if axis.min_order is not None and axis.max_order is not None:
                if axis.min_order == axis.max_order:
                    bits.append(f"|{name}| = {axis.min_order}")
                else:
                    bits.append(f"{axis.min_order} ≤ |{name}| ≤ {axis.max_order}")
            elif axis.max_order is not None:
                bits.append(f"|{name}| ≤ {axis.max_order}")
            elif axis.min_order is not None:
                bits.append(f"|{name}| ≥ {axis.min_order}")
            if axis.containing is not None:
                bits.append(f"{name} ⊇ {axis.containing}")
            if axis.within is not None:
                bits.append(f"{name} ⊆ {axis.within}")
            return ", ".join(bits)

        mech_str = _fmt_axis("M", self.mechanisms)
        if mech_str:
            parts.append(mech_str)
        if self.cause_purviews == self.effect_purviews:
            purv_str = _fmt_axis("Z", self.cause_purviews)
            if purv_str:
                parts.append(purv_str)
        else:
            c_str = _fmt_axis("Z_c", self.cause_purviews)
            e_str = _fmt_axis("Z_e", self.effect_purviews)
            if c_str:
                parts.append(c_str)
            if e_str:
                parts.append(e_str)
        if self.max_purview_order_by_mechanism_order is not None:
            caps = ", ".join(
                f"{m}→≤{p}" for m, p in self.max_purview_order_by_mechanism_order
            )
            parts.append(f"|Z| by |M|: {caps}")
        return "; ".join(parts) if parts else "unconstrained"

    def purviews(self, direction: Direction) -> AxisScope:
        """Return the limit on cause purviews or on effect purviews.

        Parameters
        ----------
        direction : Direction
            ``Direction.CAUSE`` or ``Direction.EFFECT``.
        """
        if direction == Direction.CAUSE:
            return self.cause_purviews
        return self.effect_purviews

    def purview_axis(
        self, direction: Direction, mechanism: tuple[int, ...]
    ) -> AxisScope:
        """Return the limit on the purviews of one mechanism.

        It combines the limit for ``direction`` with the one that
        ``max_purview_order_by_mechanism_order`` sets for the size of the mechanism.

        Parameters
        ----------
        direction : Direction
            ``Direction.CAUSE`` or ``Direction.EFFECT``.
        mechanism : tuple[int, ...]
            The unit indices of the mechanism.
        """
        axis = self.purviews(direction)
        if self.max_purview_order_by_mechanism_order is None:
            return axis
        cap = dict(self.max_purview_order_by_mechanism_order).get(len(mechanism))
        if cap is None:
            return axis
        if axis.explicit is not None:
            return AxisScope(explicit=tuple(e for e in axis.explicit if len(e) <= cap))
        return AxisScope(
            min_order=axis.min_order,
            max_order=cap if axis.max_order is None else min(axis.max_order, cap),
            containing=axis.containing,
            within=axis.within,
        )


def _resolve_axis(scope: AxisScope, unit_labels: Any) -> AxisScope:
    coerce = unit_labels.coerce_to_indices
    return AxisScope(
        explicit=None
        if scope.explicit is None
        else tuple(dict.fromkeys(coerce(e) for e in scope.explicit)),
        min_order=scope.min_order,
        max_order=scope.max_order,
        containing=None if scope.containing is None else coerce(scope.containing),
        within=None if scope.within is None else coerce(scope.within),
    )


def resolve_scope(scope: CESScope, unit_labels: Any) -> CESScope:
    """Return the scope with unit labels replaced by unit indices.

    Functions that take a ``scope=`` argument do this themselves.

    Parameters
    ----------
    scope : CESScope
        The scope.
    unit_labels : UnitLabels
        The labels to look up, such as ``substrate.unit_labels``.

    Raises
    ------
    TypeError
        If ``scope`` is not a :class:`CESScope`.
    ValueError
        If a label or an index is not that of a unit.
    """
    if not isinstance(scope, CESScope):
        raise TypeError(f"scope must be a CESScope or None; got {type(scope).__name__}")
    return CESScope(
        mechanisms=_resolve_axis(scope.mechanisms, unit_labels),
        cause_purviews=_resolve_axis(scope.cause_purviews, unit_labels),
        effect_purviews=_resolve_axis(scope.effect_purviews, unit_labels),
        max_purview_order_by_mechanism_order=(
            scope.max_purview_order_by_mechanism_order
        ),
    )


def _normalize_scope(scope: Any, unit_labels: Any) -> CESScope | None:
    """Return the scope with unit indices, or None if it sets no limit."""
    if scope is None:
        return None
    resolved = resolve_scope(scope, unit_labels)
    return None if resolved.is_unconstrained else resolved


def _is_connected_bitmask(mask: int, adj: list[int]) -> bool:
    """Return whether the vertices in ``mask`` induce a connected subgraph."""
    lsb = mask & -mask
    visited = lsb
    frontier = lsb
    while frontier:
        nxt = 0
        f = frontier
        while f:
            bit = f & -f
            nxt |= adj[bit.bit_length() - 1]
            f ^= bit
        frontier = (nxt & mask) & ~visited
        visited |= frontier
        if visited == mask:
            return True
    return visited == mask


def _enumerate_connected_subgraphs(
    adj: list[int],
    lo: int,
    hi: int,
    *,
    secondary_adj: list[int] | None = None,
    req_mask: int = 0,
    on_step: Any | None = None,
) -> Iterator[int]:
    """Yield all connected induced subgraphs of ``adj`` of size in ``[lo, hi]``.

    Uses the neighbor-expansion algorithm of Wernicke (2006) over local vertex
    indices ``0 .. m - 1``: each connected induced subgraph is visited once,
    and disconnected subsets are never visited. When ``secondary_adj`` is given,
    only subgraphs also connected in ``secondary_adj`` are yielded; when
    ``req_mask`` is nonzero, only supersets of ``req_mask``. ``on_step`` is called
    once per visited search node, so that a caller can limit the search by
    raising an exception.
    """
    # Each subgraph is grown from its lowest vertex, which can't come after the
    # lowest required one.
    roots = (req_mask & -req_mask).bit_length() if req_mask else len(adj)
    for root in range(roots):
        higher = -1 << (root + 1)
        # The vertices chosen, those that can be added, and all neighbors seen.
        stack = [(1 << root, adj[root] & higher, adj[root])]
        while stack:
            chosen, border, seen = stack.pop()
            if on_step is not None:
                on_step()
            size = chosen.bit_count()
            missing = req_mask & ~chosen
            if (
                size >= lo
                and not missing
                and (
                    secondary_adj is None or _is_connected_bitmask(chosen, secondary_adj)
                )
            ):
                yield chosen
            if size == hi or missing.bit_count() > hi - size:
                continue
            while border:
                bit = border & -border
                border ^= bit
                neighbors = adj[bit.bit_length() - 1]
                new = neighbors & ~seen & higher
                stack.append((chosen | bit, border | new, seen | neighbors))


def _enumerate_unpruned_combinations(
    pool: tuple[int, ...],
    lo: int,
    hi: int,
    req_units: tuple[int, ...],
) -> tuple[tuple[int, ...], ...]:
    """Enumerate all size-bounded combinations of ``pool`` containing ``req_units``."""
    if not req_units:
        return tuple(
            m for k in range(lo, hi + 1) for m in itertools.combinations(pool, k)
        )
    req_set = frozenset(req_units)
    rest = tuple(u for u in pool if u not in req_set)
    mechs: list[tuple[int, ...]] = []
    for k in range(max(lo, len(req_units)), hi + 1):
        extra = k - len(req_units)
        mechs.extend(
            tuple(sorted((*req_units, *tail)))
            for tail in itertools.combinations(rest, extra)
        )
    mechs.sort(key=lambda m: (len(m), m))
    return tuple(mechs)


def _connected_mechanism_adjacencies(
    cm: Any,
    sys_units: tuple[int, ...],
    pool: tuple[int, ...],
    req_units: tuple[int, ...],
    *,
    need_cause: bool,
    need_effect: bool,
) -> tuple[tuple[int, ...], list[int], list[int] | None, int] | None:
    """Return which units of ``pool`` share an input, and which share an output.

    Each is an adjacency list of bitmasks over the units that have the inputs or
    outputs required, which come first in the result. The graph with fewer edges
    is given first. None means that no mechanism can meet the requirements.
    """
    rows, unit_bits = _connectivity._cm_masks(cm)
    sys_mask = 0
    for u in sys_units:
        sys_mask |= unit_bits[u]

    out_mask: dict[int, int] = {}
    in_mask: dict[int, int] = dict.fromkeys(sys_units, 0)
    for u in sys_units:
        om = rows[u] & sys_mask
        out_mask[u] = om
        m_bits = om
        while m_bits:
            lsb = m_bits & -m_bits
            in_mask[lsb.bit_length() - 1] |= unit_bits[u]
            m_bits ^= lsb

    active_pool = tuple(
        u
        for u in pool
        if (not need_cause or in_mask[u] != 0) and (not need_effect or out_mask[u] != 0)
    )
    if not active_pool or (
        req_units and not frozenset(req_units) <= frozenset(active_pool)
    ):
        return None

    m = len(active_pool)
    local_idx = {u: i for i, u in enumerate(active_pool)}
    local_bits = [1 << i for i in range(m)]
    req_mask = 0
    for u in req_units:
        req_mask |= local_bits[local_idx[u]]

    def _build_shared_adj(neighbor_masks: dict[int, int]) -> tuple[list[int], int]:
        by_shared: dict[int, int] = {}
        for i, u in enumerate(active_pool):
            nb = neighbor_masks[u]
            while nb:
                lsb = nb & -nb
                v = lsb.bit_length() - 1
                by_shared[v] = by_shared.get(v, 0) | local_bits[i]
                nb ^= lsb
        adj = [0] * m
        edges = 0
        for i, u in enumerate(active_pool):
            nb = neighbor_masks[u]
            mask = 0
            while nb:
                lsb = nb & -nb
                mask |= by_shared[lsb.bit_length() - 1]
                nb ^= lsb
            mask &= ~local_bits[i]
            adj[i] = mask
            edges += mask.bit_count()
        return adj, edges

    adj_in, edges_in = _build_shared_adj(in_mask) if need_cause else ([], 0)
    adj_out, edges_out = _build_shared_adj(out_mask) if need_effect else ([], 0)
    if need_cause and need_effect:
        primary, secondary = (
            (adj_in, adj_out) if edges_in <= edges_out else (adj_out, adj_in)
        )
    elif need_cause:
        primary, secondary = adj_in, None
    else:
        primary, secondary = adj_out, None
    return active_pool, primary, secondary, req_mask


def _iter_scoped_mechanisms(
    cm: Any,
    unit_indices: Iterable[int],
    scope: CESScope,
    directions: Iterable[Direction] | None = None,
    only_positive_phi: bool = True,
    on_step: Any | None = None,
) -> Iterator[tuple[int, ...]]:
    """Yield what :func:`enumerate_scoped_mechanisms_from_cm` returns, in any order."""
    mech_axis = scope.mechanisms
    sys_units = tuple(sorted(unit_indices))

    if mech_axis.explicit is not None:
        requested = cast(tuple[tuple[int, ...], ...], mech_axis.explicit)
        for mechanism in utils.explicit_subsets(sys_units, requested):
            if on_step is not None:
                on_step()
            yield mechanism
        return

    within_set = None if mech_axis.within is None else frozenset(mech_axis.within)
    pool = tuple(u for u in sys_units if within_set is None or u in within_set)
    lo = max(1, mech_axis.min_order or 1)
    max_ord = mech_axis.max_order
    hi = len(pool) if max_ord is None else min(len(pool), max_ord)
    req_units = cast(tuple[int, ...], tuple(sorted(mech_axis.containing or ())))
    if lo > hi or not pool:
        return
    if req_units and (
        not frozenset(req_units) <= frozenset(pool) or len(req_units) > hi
    ):
        return
    if not only_positive_phi:
        for mechanism in _enumerate_unpruned_combinations(pool, lo, hi, req_units):
            if on_step is not None:
                on_step()
            yield mechanism
        return

    req_dirs = tuple(Direction.both()) if directions is None else tuple(directions)
    need_cause = Direction.CAUSE in req_dirs
    need_effect = Direction.EFFECT in req_dirs
    graph = (
        _connected_mechanism_adjacencies(
            cm,
            sys_units,
            pool,
            req_units,
            need_cause=need_cause,
            need_effect=need_effect,
        )
        if (need_cause or need_effect)
        else None
    )
    if graph is None:
        return

    active_pool, primary_adj, secondary_adj, req_mask = graph
    for mask in _enumerate_connected_subgraphs(
        primary_adj,
        lo,
        hi,
        secondary_adj=secondary_adj,
        req_mask=req_mask,
        on_step=on_step,
    ):
        units: list[int] = []
        rest = mask
        while rest:
            bit = rest & -rest
            units.append(active_pool[bit.bit_length() - 1])
            rest ^= bit
        yield tuple(units)


def enumerate_scoped_mechanisms_from_cm(
    cm: Any,
    unit_indices: Iterable[int],
    scope: CESScope,
    *,
    directions: Iterable[Direction] | None = None,
    only_positive_phi: bool = True,
    on_step: Any | None = None,
) -> tuple[tuple[int, ...], ...]:
    """Return the mechanisms in a scope, given a connectivity matrix.

    This is :func:`enumerate_scoped_mechanisms` without the need for a
    :class:`~pyphi.system.System`, for example to estimate the cost of an analysis.

    Parameters
    ----------
    cm : numpy.ndarray
        The connectivity matrix of the substrate.
    unit_indices : Iterable[int]
        The indices of the units in the system.
    scope : CESScope
        The scope, with units given as indices (see :func:`resolve_scope`).
    directions : Iterable[Direction], optional
        As in :func:`enumerate_scoped_mechanisms`.
    only_positive_phi : bool, optional
        As in :func:`enumerate_scoped_mechanisms`.
    on_step : Callable, optional
        A function without arguments that is called for each step of the search.
        It can raise an exception to stop a search that takes too long.

    Returns
    -------
    tuple[tuple[int, ...], ...]
        The unit indices of each mechanism, ordered by size and then by index.
    """
    found = _iter_scoped_mechanisms(
        cm, unit_indices, scope, directions, only_positive_phi, on_step
    )
    return tuple(sorted(found, key=lambda mechanism: (len(mechanism), mechanism)))


def enumerate_scoped_mechanisms(
    system: Any,
    scope: CESScope,
    *,
    directions: Iterable[Direction] | None = None,
    only_positive_phi: bool = True,
) -> tuple[tuple[int, ...], ...]:
    """Return the mechanisms in a scope that could have a distinction.

    By default this leaves out mechanisms that are reducible whatever the
    transition probabilities, because their units fall into groups that have no
    inputs in common (for causes) or no outputs in common (for effects).
    Mechanisms listed in ``explicit`` are never left out.

    Parameters
    ----------
    system : System
        The system.
    scope : CESScope
        The scope, with units given as indices (see :func:`resolve_scope`).
    directions : Iterable[Direction], optional
        The directions in which a mechanism must be able to be irreducible. Both
        by default.
    only_positive_phi : bool, optional
        If False, return every mechanism in the scope.

    Returns
    -------
    tuple[tuple[int, ...], ...]
        The unit indices of each mechanism, ordered by size and then by index.
    """
    return enumerate_scoped_mechanisms_from_cm(
        system.cm,
        system.unit_indices,
        scope,
        directions=directions,
        only_positive_phi=only_positive_phi,
    )
