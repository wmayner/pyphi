"""Exact search for the minimum partition of a mechanism over a purview.

For a given specified state, the minimum partition is the disintegrating
partition of the mechanism M and purview Z (Albantakis et al. 2023, Eq. 38)
with the least normalized φ (Eq. 43). The general search in
:mod:`pyphi.formalism.queries` evaluates the partitions one at a time. This
module finds the same minimum partition, ties and margin from the per-unit
factor tables of :mod:`pyphi.formalism.iit4._kernels`, whenever
:func:`applicable` holds.

A disintegrating partition is a set of parts, each a subset of M paired with a
subset of Z. Its partitioned probability is the product of the parts' forward
probabilities (Eq. 39), and each part's probability is in turn a product over
units:

- for effects, over the purview units of the part, each given the part's
  mechanism units alone, and
- for causes, over the mechanism units of the part, each given the part's
  purview units alone.

So the partitioned effect probability depends on the partition only through,
for each purview unit, the set of mechanism units that share its part; and
the partitioned cause probability only through, for each mechanism unit, the
set of purview units that share its part. Every probability can therefore be
read from the tables, without building a repertoire for each part of each
partition.

Call the units at the earlier end of the connections *sources* (the mechanism
for effects, the purview for causes) and those at the later end *targets*. The
method depends on their numbers:

- a pair with at most :data:`SEARCH_ABOVE_PARTITIONS` partitions has all of
  them tabulated and evaluated, in the order of
  :func:`pyphi.partition.all_joint_partitions`;
- with up to three targets, :mod:`pyphi.formalism.iit4._few_targets_mip`
  searches the sets of sources that each target keeps (for three targets, only
  from ten sources up);
- with up to ten sources, :mod:`pyphi.formalism.iit4._separable_mip` searches
  the set partitions of the sources;
- with 11 to 16 sources and at least four targets,
  :mod:`pyphi.formalism.iit4._mask_mip` is used if every unit is binary, and
  :mod:`pyphi.formalism.iit4._lagrangian_mip` otherwise or if the first finds
  too many candidates.

With ``mip_search="UPPER_BOUND"``, :mod:`pyphi.formalism.iit4._upper_bound_mip`
replaces these searches, though not the tabulation of small pairs. The
partition it finds need not be the minimum.

If a search finds too many candidates, a whole family of partitions may still
be proved to have φ = 0 (:mod:`pyphi.formalism.iit4._product_bounds`), and a
single pair of up to six binary units on each side is evaluated by sharing
repeated products (:mod:`pyphi.formalism.iit4._mechanism_sweep`). A pair with
at most :data:`MAX_TABULATED_PARTITIONS` partitions is otherwise tabulated
after all. For a larger one :func:`find_minimum_partition` returns ``None`` and
the caller runs the general search. Every exact method stops where the general
search stops and breaks ties as it does.

:func:`find_mice_from_tables` compares the candidate purviews of a mechanism.
It skips a purview whose upper bound on φ shows that it can be neither the
winner nor the runner-up.
"""

from __future__ import annotations

import functools
import math
import warnings
from collections.abc import Callable
from collections.abc import Iterable
from collections.abc import Iterator
from collections.abc import Sequence
from dataclasses import dataclass
from fractions import Fraction
from typing import Any
from typing import cast

import numpy as np
from numpy.typing import NDArray

from pyphi import resolve_ties
from pyphi._progress import tqdm
from pyphi.cache.policy import _FunctoolsCacheAdapter
from pyphi.cache.registry import register as _register_cache
from pyphi.combinatorics import joint_partition_count as _joint_partitions
from pyphi.conf import config
from pyphi.core import repertoire_algebra as ra
from pyphi.direction import Direction
from pyphi.formalism.queries import _reports_purview_margin
from pyphi.formalism.queries import evaluate_partition
from pyphi.measures.distribution import generalized_intrinsic_difference
from pyphi.measures.distribution import pointwise_mutual_information
from pyphi.measures.protocols import CompositeMeasure
from pyphi.measures.protocols import satisfies_composite_measure
from pyphi.models._lazy_ties import AllJointPartitionsFamily
from pyphi.models._lazy_ties import ComponentPreservingFamily
from pyphi.models._lazy_ties import PartitionFamily
from pyphi.models._lazy_ties import PartitionTieSequence
from pyphi.models._lazy_ties import first_component_preserving_partition
from pyphi.models.partitions import JointPartition
from pyphi.models.partitions import Part
from pyphi.models.state_specification import StateSpecification
from pyphi.partition import all_joint_partitions
from pyphi.partition import partition_types

from . import _cause_purviews
from . import _dependence
from . import _effect_purviews
from . import _few_targets_mip
from . import _kernels
from . import _lagrangian_mip
from . import _mask_mip
from . import _partition_scores as scores
from . import _product_bounds
from . import _purview_extensions as extensions
from . import _separable_mip
from . import _upper_bound_mip
from ._kernels import MechanismFactors
from ._kernels import Selection

_MIN_CUT_LOG2 = math.log2(_kernels.MIN_REORDERED_PRODUCT)

MAX_TABULATED_PARTITIONS = 50_000
"""Largest number of partitions of a mechanism and purview that is tabulated.

Five mechanism units over five purview units have 48,001 partitions; six
over six have 1,444,149."""

SEARCH_ABOVE_PARTITIONS = 10_000
"""Number of partitions above which a pair is searched before it is tabulated.

Tabulating takes time in proportion to the number of partitions, and a search
takes much less. Four mechanism units over five purview units have 9,195
partitions and are tabulated; five over five have 48,001 and are searched, and
tabulated only if the search cannot decide.
"""

_SUPPORTED_STRATEGIES = frozenset(
    {
        "NORMALIZED_PHI",
        "NEGATIVE_NORMALIZED_PHI",
        "SIGNED_NORMALIZED_PHI",
        "PHI",
        "NEGATIVE_PHI",
        "PURVIEW_SIZE",
        "NEGATIVE_PURVIEW_SIZE",
        "PARTITION_LEX",
        "NONE",
    }
)
"""The ``mip_tie_resolution`` components that the search reproduces."""


def _strategy() -> tuple[str, ...]:
    strategy = config.formalism.iit.mip_tie_resolution
    return (strategy,) if isinstance(strategy, str) else tuple(strategy)


def _may_tabulate(n_mechanism: int, n_purview: int) -> bool:
    return _joint_partitions(n_mechanism, n_purview) <= MAX_TABULATED_PARTITIONS


def _may_search(
    direction: Direction, n_mechanism: int, n_purview: int, *, binary: bool = True
) -> bool:
    """Whether the configured search supports this directed pair of sizes."""
    if _strategy()[0] != "NORMALIZED_PHI":
        return False
    if config.formalism.iit.mip_search == "UPPER_BOUND":
        return max(n_mechanism, n_purview) <= _upper_bound_mip.MAX_MECHANISM_UNITS
    sources, targets = (
        (n_mechanism, n_purview)
        if direction == Direction.EFFECT
        else (n_purview, n_mechanism)
    )
    return (
        _few_targets_mip.supports(direction, sources, targets)
        or (
            sources <= _separable_mip.MAX_SOURCES
            and targets <= _separable_mip.MAX_TARGETS
        )
        or (_mask_mip if binary else _lagrangian_mip).supports(sources, targets)
    )


def _configuration_is_reproduced(mechanism_measure: Any) -> bool:
    """Whether the factor tables reproduce the search that is configured."""
    iit = config.formalism.iit
    return (
        iit.mechanism_partition_scheme == "JOINT_PARTITION_ALL"
        and partition_types["JOINT_PARTITION_ALL"] is all_joint_partitions
        and mechanism_measure is generalized_intrinsic_difference
        and iit.distinction_phi_normalization == "NUM_CONNECTIONS_CUT"
        and set(_strategy()) <= _SUPPORTED_STRATEGIES
    )


def config_uses_fast_mechanism_kernel() -> bool:
    """Whether the active configuration allows the table search for mechanisms.

    Lets :mod:`pyphi.cost` and :mod:`pyphi.campaign.shards` estimate the work
    without constructing a system.
    """
    from pyphi.measures.distribution import composite_measures
    from pyphi.measures.distribution import state_aware_measures

    iit = config.formalism.iit
    if not (iit.version.startswith("IIT_4_0") and _kernels.enabled()):
        return False
    name = iit.mechanism_phi_measure
    measure = composite_measures.get(name) or state_aware_measures.get(name)
    partition_measure = getattr(measure, "partition_measure", None)
    return _configuration_is_reproduced(partition_measure or measure)


def config_mechanism_solver(
    n_mechanism: int,
    n_purview: int,
    direction: Direction | None = None,
    *,
    fast_kernel_enabled: bool | None = None,
) -> str:
    """Name the method that finds the minimum partition for given sizes.

    Parameters
    ----------
    n_mechanism, n_purview : int
        The number of mechanism units and of purview units.
    direction : Direction, optional
        When omitted, the more expensive direction is assumed.
    fast_kernel_enabled : bool, optional
        The value of :func:`config_uses_fast_mechanism_kernel`, if already known.

    Returns
    -------
    str
        ``"tabulated"``, ``"few_targets"``, ``"separable"``, ``"upper_bound"`` or
        ``"enumerated"``. A pair with 11 to 16 sources and at least four targets
        counts as ``"enumerated"``, because its search can end in the general one.
    """
    if fast_kernel_enabled is None:
        fast_kernel_enabled = config_uses_fast_mechanism_kernel()
    if not fast_kernel_enabled:
        return "enumerated"
    raw = _joint_partitions(n_mechanism, n_purview)
    if raw <= SEARCH_ABOVE_PARTITIONS:
        return "tabulated"
    iit = config.formalism.iit
    strategy = _strategy()
    normalized_first = bool(strategy) and strategy[0] == "NORMALIZED_PHI"
    if normalized_first:
        if (
            iit.mip_search == "UPPER_BOUND"
            and max(n_mechanism, n_purview) <= _upper_bound_mip.MAX_MECHANISM_UNITS
        ):
            return "upper_bound"
        # When direction is unspecified, take the conservative (more expensive)
        # orientation so direction-free callers never under-price.
        if direction is None:
            sources, targets = max(n_mechanism, n_purview), min(n_mechanism, n_purview)
        elif direction == Direction.EFFECT:
            sources, targets = n_mechanism, n_purview
        else:
            sources, targets = n_purview, n_mechanism
        check_dir = Direction.EFFECT if direction is None else direction
        if _few_targets_mip.supports(check_dir, sources, targets):
            return "few_targets"
        if (
            sources <= _separable_mip.MAX_SOURCES
            and targets <= _separable_mip.MAX_TARGETS
        ):
            return "separable"
    # Mask-search pairs (11-16 sources x 4-16 targets) remain conservatively
    # classified as ``"enumerated"`` here because crowded inputs can still
    # decline to the exhaustive fallback.
    return "tabulated" if raw <= MAX_TABULATED_PARTITIONS else "enumerated"


def _is_ascending_within(units: Sequence[int], system: Any) -> bool:
    """Whether ``units`` is a non-empty ascending selection of system units."""
    return (
        bool(units)
        and list(units) == sorted(set(units))
        and set(units) <= set(system.unit_indices)
    )


def applicable(
    system: Any,
    direction: Direction,
    mechanism: Sequence[int],
    purview: Sequence[int],
    mechanism_measure: Any,
) -> bool:
    """Whether the search gives the same result as the general search for a pair.

    It does for an unpartitioned system and a nonempty mechanism and purview in
    ascending order, under the scheme of all joint partitions, when partitions are
    compared by the generalized intrinsic difference normalized by the number of
    connections cut, and every component of ``mip_tie_resolution`` is a built-in
    one. A pair with more than :data:`MAX_TABULATED_PARTITIONS` partitions must
    also have at most sixteen units on each side, and normalized φ must be the
    first component.

    Under ``mip_search="UPPER_BOUND"`` this says only that the search can be used,
    since the partition it finds need not be the minimum.
    """
    return (
        _kernels.enabled()
        and _kernels.supports(system)
        and _configuration_is_reproduced(mechanism_measure)
        and _is_ascending_within(mechanism, system)
        and _is_ascending_within(purview, system)
        and (
            _may_tabulate(len(mechanism), len(purview))
            or _may_search(
                direction,
                len(mechanism),
                len(purview),
                binary=all(
                    size == 2 for size in system.substrate.factored_tpm.alphabet_sizes
                ),
            )
        )
    )


# ---- tabulated partitions ----


@dataclass(frozen=True)
class JointPartitionTable:
    """Every partition of m mechanism units and z purview units.

    Units are named by position: mechanism unit ``a`` is the ``a``-th
    mechanism unit, purview unit ``j`` the ``j``-th purview unit.

    Attributes
    ----------
    mechanism_of : numpy.ndarray
        Shape ``(rows, z)``. Entry ``[r, j]`` is the set of mechanism units
        in the part of partition r that holds purview unit j, as a bitmask.
    purview_of : numpy.ndarray
        Shape ``(rows, m)``. Entry ``[r, a]`` is the set of purview units in
        the part of partition r that holds mechanism unit a, as a bitmask.
    blocks : tuple
        The distinct sequences of mechanism parts, each a tuple of tuples of
        mechanism units. A part may be empty.
    blocks_of : numpy.ndarray
        For each row, the index into ``blocks`` of its mechanism parts.
    part_of : numpy.ndarray
        Shape ``(rows, z)``. Entry ``[r, j]`` is the index of the part that
        holds purview unit j.
    inv_binary_max_phi : numpy.ndarray
        Reciprocal number of connections cut in each row, common to
        both directions for binary units.
    """

    mechanism_of: NDArray[np.uint16]
    purview_of: NDArray[np.uint16]
    blocks: tuple[tuple[tuple[int, ...], ...], ...]
    blocks_of: NDArray[np.int32]
    part_of: NDArray[np.uint8]
    inv_binary_max_phi: NDArray[np.float64]

    def __len__(self) -> int:
        return len(self.blocks_of)

    def partition(self, row: int) -> _separable_mip.PositionalPartition:
        """Return partition ``row`` as pairs of mechanism part and purview part.

        Equal to the partition that
        :func:`pyphi.partition.all_joint_partitions` yields at that
        position, part for part, with units named by position.
        """
        blocks = self.blocks[self.blocks_of[row]]
        purviews: list[list[int]] = [[] for _ in blocks]
        for j, index in enumerate(self.part_of[row].tolist()):
            purviews[index].append(j)
        return tuple(zip(blocks, map(tuple, purviews), strict=True))


@functools.lru_cache(maxsize=128)
def joint_partition_table(n_mechanism: int, n_purview: int) -> JointPartitionTable:
    """Tabulate the partitions of a mechanism and purview of the given sizes.

    The rows follow :func:`pyphi.partition.all_joint_partitions`, which is
    called to produce them, so the table holds exactly the partitions of the
    general search, in its order.
    """
    mechanism = tuple(range(n_mechanism))
    purview = tuple(range(n_purview))
    mechanism_of: list[list[int]] = []
    purview_of: list[list[int]] = []
    part_of: list[list[int]] = []
    blocks: list[tuple[tuple[int, ...], ...]] = []
    blocks_of: list[int] = []
    # Both sides use positional indices. Each subset recurs across many
    # partitions, so build its mask once for this table.
    masks: dict[tuple[int, ...], int] = {(): 0}
    for partition in all_joint_partitions(mechanism, purview):
        mechanism_parts = tuple(part.mechanism for part in partition)
        if not blocks or blocks[-1] != mechanism_parts:
            blocks.append(mechanism_parts)
        blocks_of.append(len(blocks) - 1)
        mechanism_row = [0] * n_purview
        purview_row = [0] * n_mechanism
        part_row = [0] * n_purview
        for index, part in enumerate(partition):
            for subset in (part.mechanism, part.purview):
                if subset not in masks:
                    masks[subset] = sum(1 << i for i in subset)
            mechanism_mask = masks[part.mechanism]
            purview_mask = masks[part.purview]
            for j in part.purview:
                mechanism_row[j] = mechanism_mask
                part_row[j] = index
            for a in part.mechanism:
                purview_row[a] = purview_mask
        mechanism_of.append(mechanism_row)
        purview_of.append(purview_row)
        part_of.append(part_row)
    mechanism_arr = np.array(mechanism_of, dtype=np.uint16).reshape(-1, n_purview)
    purview_arr = np.array(purview_of, dtype=np.uint16).reshape(-1, n_mechanism)
    # Each retained edge contributes once, in either direction.
    intact = np.bitwise_count(mechanism_arr).sum(axis=1, dtype=np.int64)
    table = JointPartitionTable(
        mechanism_of=mechanism_arr,
        purview_of=purview_arr,
        blocks=tuple(blocks),
        blocks_of=np.array(blocks_of, dtype=np.int32),
        part_of=np.array(part_of, dtype=np.uint8).reshape(-1, n_purview),
        inv_binary_max_phi=1.0 / (n_mechanism * n_purview - intact),
    )
    for array in (
        table.mechanism_of,
        table.purview_of,
        table.blocks_of,
        table.part_of,
        table.inv_binary_max_phi,
    ):
        array.setflags(write=False)
    return table


_register_cache(
    _FunctoolsCacheAdapter("kernel.joint_partition_table", joint_partition_table)
)


# ---- selection ----


def mechanism_factors(
    system: Any,
    direction: Direction,
    mechanism: tuple[int, ...],
    purview: tuple[int, ...],
    specified_state: tuple[int, ...],
    repertoire: Any,
) -> MechanismFactors:
    """Gather what determines φ over every partition of a pair.

    Parameters
    ----------
    system : pyphi.system.System
        The system.
    direction : Direction
        ``CAUSE`` or ``EFFECT``.
    mechanism, purview : tuple[int, ...]
        The mechanism and the purview, ascending.
    specified_state : tuple[int, ...]
        The specified state of the purview.
    repertoire : numpy.ndarray
        The cause or effect repertoire of the mechanism over the purview,
        whose value at the specified state is the selectivity.
    """
    all_sizes = system.substrate.factored_tpm.alphabet_sizes
    # The source of a connection is the unit at its earlier end: a mechanism
    # unit for effects, a purview unit for causes.
    sources = mechanism if direction == Direction.EFFECT else purview
    binary = all(size == 2 for size in all_sizes)
    return MechanismFactors(
        factors=_kernels.factor_tables(system).intact_factors(
            direction, mechanism, purview, specified_state
        ),
        selectivity=float(np.asarray(repertoire).squeeze()[specified_state]),
        probability=float(
            ra.checked_forward_probability(
                system, direction, mechanism, purview, specified_state
            )
        ),
        source_sizes=None if binary else tuple(int(all_sizes[i]) for i in sources),
    )


def _select(
    values: MechanismFactors,
    shared: NDArray[np.integer],
    signed_phi: NDArray[np.float64],
    lex_key: Callable[[int], Any],
    inv_max_phi: NDArray[np.float64] | None = None,
    replay: Callable[[int], scores.Loss] | None = None,
    roundoff: float = 0.0,
) -> tuple[NDArray[np.intp], NDArray[np.float64]]:
    """Apply ``mip_tie_resolution`` to evaluated partitions.

    Parameters
    ----------
    values : MechanismFactors
        The pair's factors.
    shared : numpy.ndarray
        One row of bitmasks per partition, in enumeration order.
    signed_phi : numpy.ndarray
        φ of each partition before the positive-part operator.
    lex_key : Callable[[int], bytes]
        The canonical key of a row's partition.
    inv_max_phi : numpy.ndarray, optional
        Precomputed ``1.0 / maximum_possible_phi`` for binary tabulated rows.
    replay : callable, optional
        Returns the exact φ of a row.
    roundoff : float, optional
        How close to the minimum a value must be to be recomputed exactly.

    Returns
    -------
    tuple[numpy.ndarray, numpy.ndarray]
        The rows that tie as the minimum partition, ascending, and every
        row's normalized φ before the positive-part operator.
    """
    signed_normalized = (
        signed_phi * inv_max_phi
        if inv_max_phi is not None
        else values.signed_normalized_phi(signed_phi, shared)
    )
    phi = np.maximum(signed_phi, 0.0)
    normalized = np.maximum(signed_normalized, 0.0)

    def constant(rows: NDArray[np.intp]) -> list[int]:
        return [0] * len(rows)

    keys = {
        "NORMALIZED_PHI": lambda rows: normalized[rows],
        "NEGATIVE_NORMALIZED_PHI": lambda rows: -normalized[rows],
        "SIGNED_NORMALIZED_PHI": lambda rows: signed_normalized[rows],
        "PHI": lambda rows: phi[rows],
        "NEGATIVE_PHI": lambda rows: -phi[rows],
        # Every partition has the same purview.
        "PURVIEW_SIZE": constant,
        "NEGATIVE_PURVIEW_SIZE": constant,
        "PARTITION_LEX": lambda rows: [lex_key(int(row)) for row in rows],
    }
    ties = _kernels.resolve_rows(
        _strategy(), len(signed_phi), keys, replay=replay, guard=roundoff
    )
    return ties, signed_normalized


@dataclass(frozen=True, slots=True)
class _PendingSelection:
    """The φ of a minimum partition, whose partitions and margin are built on request."""

    signed_phi_0: float
    signed_normalized_0: float
    _winner_partition: Callable[[], JointPartition]
    _to_selection: Callable[[], Selection | None]

    @property
    def phi(self) -> float:
        return max(0.0, self.signed_phi_0)

    @property
    def normalized_phi(self) -> float:
        return max(0.0, self.signed_normalized_0)

    @property
    def signed_normalized_phi(self) -> float:
        return self.signed_normalized_0

    @property
    def winner_partition(self) -> JointPartition:
        return self._winner_partition()

    def to_selection(self) -> Selection | None:
        """Build the partitions that tie and those that may set the margin."""
        return self._to_selection()


def _partition_reader(
    positional: Callable[[int], _separable_mip.PositionalPartition],
    mechanism: tuple[int, ...],
    purview: tuple[int, ...],
    labels: Any,
) -> Callable[[int], JointPartition]:
    """Return a function that builds the partition of a row once, on first use."""
    by_row: dict[int, JointPartition] = {}

    def partition(row: int) -> JointPartition:
        if row not in by_row:
            by_row[row] = _materialize(positional(row), mechanism, purview, labels)
        return by_row[row]

    return partition


def _regrouped_binary_score(
    values: MechanismFactors,
    direction: Direction,
    masks: NDArray[np.integer],
    partition: _separable_mip.PositionalPartition,
) -> float | None:
    """Return φ with factors multiplied part by part, if that changes the product."""
    # Binary means and the intact product already agree with the general
    # sweep. For a single row we need none of the multi-row scorer's caches.
    factors = [float(values.factors[i, mask]) for i, mask in enumerate(masks)]
    side = 0 if direction == Direction.CAUSE else 1
    parts: list[float] = []
    for part in partition:
        p = 1.0
        for i in part[side]:
            p *= factors[i]
        parts.append(p)
    q = ra._probability_product(parts)
    # An identical binary64 product gives the same score.
    if q == math.prod(factors):
        return None
    return float(
        generalized_intrinsic_difference(values.probability, q, values.selectivity)
    )


def _score_roundoff(n_targets: int, sizes: Sequence[int]) -> float:
    """Return the rounding allowance for comparing two values of φ.

    It covers both values, including the logarithm and the normalization.
    """
    steps = 1 + sum(k for k in sizes if k > 2)
    return (16 + 4 * n_targets * steps) * math.ulp(1.0)


def _lazy_mech_lex_key(
    system: Any,
    mechanism: tuple[int, ...],
    purview: tuple[int, ...],
    specified_state: Any,
    partition: Callable[[int], Any],
) -> Callable[[int], Any]:
    """Return a row lex-key callback that canonicalizes lazily on first tie."""
    canonical_key: Any = None

    def key(row: int) -> Any:
        nonlocal canonical_key
        if canonical_key is None:
            from pyphi.automorphism import canonical_partition_key_fn

            canonical_key = canonical_partition_key_fn(
                system,
                mechanism=mechanism,
                purview=purview,
                specified_state=specified_state,
            )
        return canonical_key(partition(row))

    return key


def _select_pending(
    system: Any,
    direction: Direction,
    mechanism: tuple[int, ...],
    purview: tuple[int, ...],
    specified_state: tuple[int, ...],
    repertoire: Any,
    *,
    values: MechanismFactors | None = None,
    phi_cutoff: float | None = None,
    compare_states: bool = False,
) -> _PendingSelection | None:
    """Find the minimum partition from the tables, deferring the partition objects.

    With ``phi_cutoff``, the search raises
    :exc:`pyphi.formalism.iit4._separable_mip.BelowCutoff` as soon as φ is proved
    to be smaller.
    """
    direct = values is None
    if values is None:
        values = mechanism_factors(
            system, direction, mechanism, purview, specified_state, repertoire
        )
    shortcircuit = bool(config.formalism.iit.shortcircuit_sia)

    # With at most two binary targets there is only one product grouping.
    # Regrouping t factors incurs O(t) rounding steps. A nonbinary mean
    # can also sum its inputs in a different order. Allow for both ends
    # of a comparison, including the logarithm and normalization.
    review = values.n_targets >= 3 or values.source_sizes is not None
    alphabets: Sequence[int] = ()
    if values.source_sizes is not None:
        alphabets = system.substrate.factored_tpm.alphabet_sizes
    roundoff = _score_roundoff(values.n_targets, alphabets)
    replay = scores.Replay(
        system,
        {direction: specified_state},
        pair=(mechanism, purview),
        selectivity=values.selectivity,
    )
    roundoff = max(roundoff, scores.GUARD)

    def review_stop(signed: NDArray[np.float64], shared: NDArray[np.integer]) -> None:
        for row in np.flatnonzero(signed <= roundoff):
            if signed[row] < -roundoff:
                break
            signed[row] = replay.laws[0].retained(shared[row]).raw_value()
            if signed[row] <= 0:
                break

    exact_products = _kernels.factor_tables(system).exact_products
    stop_check = None if exact_products else review_stop

    sizes = (len(mechanism), len(purview))
    found = None
    if _joint_partitions(*sizes) > SEARCH_ABOVE_PARTITIONS and _may_search(
        direction, *sizes, binary=values.source_sizes is None
    ):
        if config.formalism.iit.mip_search == "UPPER_BOUND":
            found = _upper_bound_mip.search_mechanism_mip(
                values,
                direction,
                shortcircuit=shortcircuit,
                phi_cutoff=phi_cutoff,
            )
        else:
            try:
                found = _searched(
                    values,
                    direction,
                    *sizes,
                    shortcircuit,
                    phi_cutoff=phi_cutoff,
                    review_stop=stop_check,
                    roundoff=roundoff,
                    replay=replay,
                )
            except (_mask_mip.CertifiedZero, _separable_mip.TooManyPartitions) as reason:
                pending = _resolve_too_many_partitions(
                    reason,
                    system,
                    values,
                    direction,
                    mechanism,
                    purview,
                    specified_state,
                    shortcircuit=shortcircuit,
                    phi_cutoff=phi_cutoff,
                    roundoff=roundoff,
                    direct=direct,
                    replay=replay,
                )
                if pending is not None:
                    return pending
    if found is None and _may_tabulate(*sizes):
        found = _tabulated(
            values, direction, *sizes, shortcircuit, review_stop=stop_check
        )
    if found is None:
        return None
    shared, signed_phi, positional, complete, beyond, inv_max_phi = found

    unit_labels = system.unit_labels
    partition = _partition_reader(positional, mechanism, purview, unit_labels)

    @functools.cache
    def replay_row(row: int) -> scores.Loss:
        if exact_products:
            # Every factor and product fits in the binary64 significand.
            if not values.probability or not values.selectivity:
                return scores.ZERO
            masks = shared[row]
            q = math.prod(values.factors[np.arange(len(masks)), masks].tolist())
            k = values.n_sources * len(masks) - int(np.bitwise_count(masks).sum())
            return scores.Loss(
                Fraction(values.probability) / Fraction(q),
                Fraction(values.selectivity),
                1 << k,
            )
        return replay.laws[0].retained(shared[row])

    ties, signed_normalized = _select(
        values,
        shared,
        signed_phi,
        _lazy_mech_lex_key(system, mechanism, purview, specified_state, partition),
        inv_max_phi=inv_max_phi,
        replay=replay_row,
        roundoff=roundoff,
    )
    winner = int(ties[0])
    # Even with just one specified state, regrouping three binary factors
    # can change which purview wins or sets the margin. The complete cut
    # has all targets in one part and needs no correction.
    score = None
    binary = values.source_sizes is None
    if not direct and binary and review and any(shared[winner]):
        score = _regrouped_binary_score(
            values, direction, shared[winner], positional(winner)
        )
    elif compare_states and not binary:
        # Mixed purviews have a separate guard. Settle state ties before
        # choosing the score to compare across purviews.
        probability = ra.checked_forward_probability(
            system, direction, mechanism, purview, specified_state
        )
        q = ra.partitioned_repertoire(
            system,
            direction,
            partition(winner),
            mechanism_measure=cast(CompositeMeasure, generalized_intrinsic_difference),
            state=specified_state,
        )
        score = float(
            generalized_intrinsic_difference(probability, q, values.selectivity)
        )
    # numerics: exact — screen for replay before comparing purviews.
    if not exact_products and abs(float(signed_phi[winner])) <= max(
        roundoff, scores.REPORT_GUARD * values.selectivity
    ):
        score = replay_row(winner).raw_value()
    if score is not None:
        signed_phi[winner] = score
        if inv_max_phi is not None:
            signed_normalized[winner] = score * inv_max_phi[winner]
        else:
            row = slice(winner, winner + 1)
            signed_normalized[row] = values.signed_normalized_phi(
                signed_phi[row], shared[row]
            )

    @functools.cache
    def build_selection() -> Selection | None:
        nearest: Iterable[JointPartition] = ()
        if complete:
            rows = _kernels.nearest_rows(signed_normalized, winner, roundoff=roundoff)
            nearest = _kernels.Neighbors(rows, partition)
            if not nearest:
                further = beyond()
                if further is None:
                    return None
                nearest = tuple(
                    _materialize(other, mechanism, purview, unit_labels)
                    for other in further
                )
        return Selection(
            ties=tuple(partition(int(row)) for row in ties),
            signed_phi=tuple(float(signed_phi[row]) for row in ties),
            runner_up=None,
            nearest=nearest,
            complete=complete,
        )

    return _PendingSelection(
        signed_phi_0=float(signed_phi[winner]),
        signed_normalized_0=float(signed_normalized[winner]),
        _winner_partition=lambda: partition(winner),
        _to_selection=build_selection,
    )


def find_minimum_partition(
    system: Any,
    direction: Direction,
    mechanism: tuple[int, ...],
    purview: tuple[int, ...],
    specified_state: tuple[int, ...],
    repertoire: Any,
) -> Selection | None:
    """Find the minimum partition of a mechanism over a purview.

    Parameters
    ----------
    system : pyphi.system.System
        The system.
    direction : Direction
        ``CAUSE`` or ``EFFECT``.
    mechanism, purview : tuple[int, ...]
        A pair for which :func:`applicable` holds.
    specified_state : tuple[int, ...]
        The specified state of the purview.
    repertoire : numpy.ndarray
        The cause or effect repertoire of the mechanism over the purview.

    Returns
    -------
    Selection or None
        The selected partitions, or ``None`` if the search cannot decide because a
        product of probabilities could underflow or too many partitions are close
        to the minimum. The caller then runs the general search.

    Notes
    -----
    Ties are resolved as in the general search. With ``shortcircuit_sia``, only the
    partitions up to the first over which signed φ is zero or negative can be
    selected; that partition has the least possible normalized φ, zero.
    """
    pending = _select_pending(
        system, direction, mechanism, purview, specified_state, repertoire
    )
    if pending is None:
        return None
    return pending.to_selection()


def _materialize(
    positional: _separable_mip.PositionalPartition,
    mechanism: tuple[int, ...],
    purview: tuple[int, ...],
    unit_labels: Any,
) -> JointPartition:
    return JointPartition(
        *(
            Part(
                tuple(mechanism[a] for a in mechanism_part),
                tuple(purview[j] for j in purview_part),
                unit_labels=unit_labels,
            )
            for mechanism_part, purview_part in positional
        ),
        unit_labels=unit_labels,
    )


_Found = tuple[
    NDArray[np.integer],
    NDArray[np.float64],
    Callable[[int], _separable_mip.PositionalPartition],
    bool,
    Callable[[], Sequence[_separable_mip.PositionalPartition] | None],
    NDArray[np.float64] | None,
]
"""The partitions to select among, as a tuple of six items.

1. The bitmasks of the partitions, one row for each.
2. φ of each partition, before the positive-part operator.
3. A function from a row to its partition.
4. Whether they stand for every partition, so that the margin is known.
5. A function that returns the partitions nearest above the minimum partition, for
   use when that is the only row, or ``None`` if they can't be determined.
6. The reciprocal of the maximum possible φ of each partition, or ``None``. It is
   given only for binary units, when all partitions were tabulated.
"""


def _tabulated(
    values: MechanismFactors,
    direction: Direction,
    n_mechanism: int,
    n_purview: int,
    shortcircuit: bool,
    *,
    review_stop: _separable_mip.StopReview | None = None,
) -> _Found | None:
    """Evaluate every partition of the pair, up to the first that stops the search."""
    table = joint_partition_table(n_mechanism, n_purview)
    shared: NDArray[np.integer] = (
        table.mechanism_of if direction == Direction.EFFECT else table.purview_of
    )
    return _score_rows(
        values,
        shared,
        table.partition,
        shortcircuit,
        review_stop=review_stop,
        inv_max_phi=table.inv_binary_max_phi if values.source_sizes is None else None,
    )


def _score_rows(
    values: MechanismFactors,
    shared: NDArray[np.integer],
    partition: Callable[[int], _separable_mip.PositionalPartition],
    shortcircuit: bool,
    *,
    inv_max_phi: NDArray[np.float64] | None = None,
    last: _separable_mip.PositionalPartition | None = None,
    review_stop: _separable_mip.StopReview | None = None,
) -> _Found | None:
    """Evaluate rows that include the minimum partition and all its possible rivals.

    The rows are in enumeration order. With ``shortcircuit`` they end at the first
    over which φ is zero or negative. If they are only some of the partitions,
    ``last`` is the final partition of the full enumeration: a search that stops
    there still covers every partition, so its margin is known.
    """
    signed_phi = values.signed_phi(shared)
    if signed_phi is None:
        return None
    n = len(signed_phi)
    complete = True
    if shortcircuit:
        if review_stop is not None:
            review_stop(signed_phi, shared)
        stop = _kernels.first_reducible(np.maximum(signed_phi, 0.0))
        if stop is not None:
            n = stop + 1
            complete = n == len(shared) and (last is None or partition(stop) == last)
    return (
        shared[:n],
        signed_phi[:n],
        partition,
        complete,
        lambda: (),
        inv_max_phi[:n] if inv_max_phi is not None else None,
    )


def _may_stop_at_complete_cut(values: MechanismFactors, tolerance: float) -> bool:
    """Whether φ over the complete cut might be small enough to stop the search.

    This is a cheap test before the complete cut is evaluated. For p ≥ q,
    log₂(p / q) ≥ 1 − q / p, and the test allows a factor of two in this lower
    bound. The evaluated φ still decides whether the search stops.
    """
    p = float(values.probability)
    q = math.prod(values.factors[:, 0].tolist())
    return float(values.selectivity) * (p - q) <= 2 * tolerance * p


def _resolve_too_many_partitions(
    reason: _mask_mip.CertifiedZero | _separable_mip.TooManyPartitions,
    system: Any,
    values: MechanismFactors,
    direction: Direction,
    mechanism: tuple[int, ...],
    purview: tuple[int, ...],
    specified_state: tuple[int, ...],
    *,
    shortcircuit: bool,
    phi_cutoff: float | None,
    roundoff: float,
    direct: bool,
    replay: scores.Replay,
) -> _PendingSelection | None:
    """Settle a pair whose search found too many candidates, or return ``None``.

    It succeeds if a family of partitions is proved to have φ = 0, or if repeated
    products let every partition of a small binary pair be evaluated.
    """
    precision = int(config.numerics.precision)
    strategy = _strategy()
    zero_cert = (
        reason.certificate
        if isinstance(reason, _mask_mip.CertifiedZero)
        else _product_bounds.certify_zero_tie_family(
            values,
            direction,
            mechanism,
            purview,
            strategy,
            shortcircuit=shortcircuit,
            counts=replay.laws[0].binary_counts if values.source_sizes is None else None,
        )
    )
    if zero_cert is not None:
        tol = max(10.0**-precision, roundoff)
        if _cutoff_ratio(values, phi_cutoff, tol, shortcircuit) is not None:
            raise _separable_mip.BelowCutoff
        return _pending_from_zero_cert(zero_cert, mechanism, purview, system.unit_labels)
    if (
        direct
        and not _may_tabulate(len(mechanism), len(purview))
        and values.source_sizes is None
        and strategy == ("NORMALIZED_PHI", "NEGATIVE_PHI")
    ):
        from . import _mechanism_sweep

        selection = _mechanism_sweep.repeated_scores(
            system,
            direction,
            mechanism,
            purview,
            specified_state,
            values.selectivity,
            shortcircuit,
        )
        if selection is not None:
            phi = selection.signed_phi[0]
            return _PendingSelection(
                phi,
                phi * (1.0 / selection.ties[0].num_connections_cut()),
                lambda: selection.ties[0],
                lambda: selection,
            )
    return None


def _cutoff_ratio(
    values: MechanismFactors,
    phi_cutoff: float | None,
    tolerance: float,
    shortcircuit: bool,
) -> float | None:
    """Return the normalized φ that proves a purview to be below a cutoff.

    φ over the minimum partition is its normalized φ times its maximum possible φ,
    which is at most ``k_max``. Any partition whose normalized φ is below the
    returned value therefore proves that φ over the purview is below
    ``phi_cutoff``. Returns ``None`` if there is no cutoff, or if it is within
    rounding of zero.
    """
    if phi_cutoff is None:
        return None
    k_max = values.n_targets * (
        values.n_sources
        if values.source_sizes is None
        else math.fsum(math.log2(size) for size in values.source_sizes)
    )
    pad = max((10.0 + k_max) * tolerance, 1e-9) * max(1.0, abs(phi_cutoff))
    if phi_cutoff <= pad:
        return None
    ratio = (phi_cutoff - pad) / k_max
    if shortcircuit and ratio <= tolerance:
        return None
    return ratio


def _pending_from_zero_cert(
    cert: _product_bounds.ZeroTieCertificate,
    mechanism: tuple[int, ...],
    purview: tuple[int, ...],
    unit_labels: Any,
) -> _PendingSelection:
    """Build the selection for a family of partitions proved to have φ = 0."""
    if cert.single_prefix_stop:
        if cert.components is None:
            winner_partition = AllJointPartitionsFamily(
                mechanism, purview, unit_labels=unit_labels
            ).unrank(0)
        else:
            found_first = first_component_preserving_partition(
                mechanism, purview, cert.components, unit_labels=unit_labels
            )
            assert found_first is not None
            winner_partition = found_first

        @functools.cache
        def build_prefix_selection() -> Selection:
            return Selection(
                ties=(winner_partition,),
                signed_phi=(0.0,),
                runner_up=None,
                nearest=(),
                complete=False,
                symbolic_ties=None,
            )

        return _PendingSelection(
            0.0,
            0.0,
            lambda: winner_partition,
            build_prefix_selection,
        )

    family: PartitionFamily = (
        AllJointPartitionsFamily(mechanism, purview, unit_labels=unit_labels)
        if cert.components is None
        else ComponentPreservingFamily(
            mechanism, purview, cert.components, unit_labels=unit_labels
        )
    )
    winner_partition = family.unrank(0)

    # One pending selection may serve many tied states of this purview.
    @functools.cache
    def build_selection() -> Selection:
        # Every other family member is an exact zero-margin witness.
        # Resolve these ranks once even when many states share the proof.
        nearest = (family[1],) if family.size == 2 else (family[1], family[-1])
        return Selection(
            ties=(winner_partition,),
            signed_phi=(0.0,),
            runner_up=None,
            nearest=nearest,
            complete=True,
            symbolic_ties=family,
        )

    return _PendingSelection(
        0.0,
        0.0,
        lambda: winner_partition,
        build_selection,
    )


def _searched(
    values: MechanismFactors,
    direction: Direction,
    n_mechanism: int,
    n_purview: int,
    shortcircuit: bool,
    *,
    phi_cutoff: float | None = None,
    review_stop: _separable_mip.StopReview | None = None,
    roundoff: float = 0.0,
    replay: scores.Replay | None = None,
) -> _Found | None:
    """Find the partitions of a large pair that the general search could select."""
    if not (
        np.all(values.factors > 0)
        and math.isfinite(values.selectivity)
        and values.selectivity > 0
        and math.isfinite(values.probability)
        and values.probability > 0
        # A skipped partition can underflow even when its flat product
        # rounds to a normal float.
        and math.prod(values.factors.min(axis=1).tolist())
        >= _kernels.MIN_REORDERED_PRODUCT
    ):
        return None
    # Widen candidate collection only. The final comparison replays
    # ambiguous rows, including every possible stopping boundary.
    tolerance = max(scores.GUARD, roundoff)
    if shortcircuit and _may_stop_at_complete_cut(values, tolerance):
        # The complete cut comes first. If it stops the sweep, even a
        # tie among all partitions requires only this row.
        shared = np.zeros((1, values.n_targets), dtype=np.int64)
        first = values.signed_phi(shared)
        if first is None:
            return None
        whole = ((tuple(range(n_mechanism)), ()), ((), tuple(range(n_purview))))
        if review_stop is not None:
            review_stop(first, shared)
        if _kernels.first_reducible(np.maximum(first, 0.0)) is not None:
            return shared, first, lambda _: whole, n_mechanism == 1, lambda: (), None
    cutoff_ratio = _cutoff_ratio(values, phi_cutoff, tolerance, shortcircuit)
    # The early-stop prefix can resolve crowded searches on either side
    # of the source limit. Only extend the full search for pairs beyond
    # both the separable and the few-target searches.
    sources, targets = values.n_sources, values.n_targets
    extend = _mask_mip.supports(sources, targets)
    if extend or (
        shortcircuit
        and min(sources, targets) >= 2
        and max(sources, targets) > _separable_mip.MAX_SOURCES
    ):
        found = _score_large(
            values,
            direction,
            n_mechanism,
            n_purview,
            tolerance,
            shortcircuit,
            cutoff_ratio,
            review_stop,
            prefix_only=not extend,
            replay=replay,
        )
        if extend or found is not None:
            return found
    # For three targets the general search is cheaper below ten sources.
    if _few_targets_mip.supports(direction, values.n_sources, values.n_targets) and (
        values.n_targets < 3 or values.n_sources >= _separable_mip.MAX_SOURCES
    ):
        subset = _few_targets_mip.candidates(
            values, direction, tolerance, cutoff_ratio=cutoff_ratio
        )
        return (
            None
            if subset is None
            else _score_rows(
                values,
                subset.shared,
                subset.partitions.__getitem__,
                shortcircuit,
                review_stop=review_stop,
                last=_separable_mip.last_partition(n_mechanism, n_purview),
            )
        )
    search = _separable_mip.Search(
        values, direction, n_mechanism, n_purview, tolerance, roundoff=roundoff
    )
    return _score_separable(search, shortcircuit, cutoff_ratio, review_stop)


def _score_large(
    values: MechanismFactors,
    direction: Direction,
    n_mechanism: int,
    n_purview: int,
    tolerance: float,
    shortcircuit: bool,
    cutoff_ratio: float | None,
    review_stop: _separable_mip.StopReview | None,
    *,
    prefix_only: bool,
    replay: scores.Replay | None = None,
) -> _Found | None:
    """Search a pair with more than ten sources or targets, first by masks.

    Lagrangian bounds follow if some unit is not binary or there are too many
    candidates. With ``prefix_only``, only the first partitions are tested, in case
    the search stops there.
    """
    if values.source_sizes is None:
        try:
            return _score_masks(
                values,
                direction,
                n_mechanism,
                n_purview,
                tolerance,
                shortcircuit,
                cutoff_ratio,
                review_stop,
                prefix_only=prefix_only,
                replay=replay,
            )
        except _separable_mip.TooManyPartitions:
            if prefix_only:
                raise
    if prefix_only:
        return None
    return _score_lagrangian(
        values,
        direction,
        n_mechanism,
        n_purview,
        tolerance,
        shortcircuit,
        cutoff_ratio,
        review_stop,
        replay=replay,
    )


def _score_lagrangian(
    values: MechanismFactors,
    direction: Direction,
    n_mechanism: int,
    n_purview: int,
    tolerance: float,
    shortcircuit: bool,
    cutoff_ratio: float | None,
    review_stop: _separable_mip.StopReview | None,
    *,
    replay: scores.Replay | None = None,
) -> _Found | None:
    """Evaluate the candidates found by :mod:`pyphi.formalism.iit4._lagrangian_mip`."""
    result = _lagrangian_mip.search(
        values,
        direction,
        tolerance,
        shortcircuit,
        cutoff_ratio,
        review_stop=review_stop,
        replay=replay,
        strategy=_strategy(),
    )
    if result is None:
        return None
    scored = _score_rows(
        values,
        result.shared,
        result.partitions.__getitem__,
        shortcircuit,
        review_stop=review_stop,
        last=_separable_mip.last_partition(n_mechanism, n_purview),
    )
    if scored is None:
        return None
    shared, signed_phi, partition, complete, _, inv_max_phi = scored
    return (
        shared,
        signed_phi,
        partition,
        complete and result.complete,
        result.beyond,
        inv_max_phi,
    )


def _score_masks(
    values: MechanismFactors,
    direction: Direction,
    n_mechanism: int,
    n_purview: int,
    tolerance: float,
    shortcircuit: bool,
    cutoff_ratio: float | None,
    review_stop: _separable_mip.StopReview | None,
    *,
    prefix_only: bool,
    replay: scores.Replay | None = None,
) -> _Found | None:
    """Evaluate the candidates found by :mod:`pyphi.formalism.iit4._mask_mip`.

    A batch that holds only the first partitions is accepted only if the search
    stops within it.
    """
    for shared, parts, prefix in _mask_mip.batches(
        values,
        direction,
        tolerance,
        shortcircuit,
        cutoff_ratio,
        prefix_only=prefix_only,
        replay=replay,
        strategy=_strategy(),
    ):
        found = _score_rows(
            values,
            shared,
            parts.__getitem__,
            shortcircuit,
            review_stop=review_stop,
            last=_separable_mip.last_partition(n_mechanism, n_purview),
        )
        if not prefix or (found is not None and not found[3]):
            return found
    return None


def _score_separable(
    search: _separable_mip.Search,
    shortcircuit: bool,
    cutoff_ratio: float | None,
    review_stop: _separable_mip.StopReview | None = None,
) -> _Found | None:
    """Evaluate the candidates found by :mod:`pyphi.formalism.iit4._separable_mip`.

    The partitions nearest above a unique minimum are searched for only when the
    margin is needed.
    """
    values = search.values
    candidates = search.candidates(
        shortcircuit=shortcircuit, cutoff_ratio=cutoff_ratio, review_stop=review_stop
    )
    if candidates is None:
        return None
    signed_phi = candidates.signed_phi
    if signed_phi is None:
        signed_phi = values.signed_phi(candidates.shared)
        if signed_phi is None:
            return None

    def beyond() -> Sequence[_separable_mip.PositionalPartition] | None:
        further = search.beyond()
        if further is None:
            return None
        phi = values.signed_phi(further.shared)
        if phi is None:
            return None
        normalized = values.signed_normalized_phi(phi, further.shared)
        winner = further.partitions.index(candidates.partitions[0])
        rows = _kernels.nearest_rows(normalized, winner, roundoff=search.roundoff)
        return [further.partitions[int(row)] for row in rows]

    return (
        candidates.shared,
        signed_phi,
        candidates.partitions.__getitem__,
        candidates.complete,
        beyond,
        None,
    )


# ---- the analysis of the minimum partition ----


def _evaluate_selection(
    system: Any,
    specified_state: Any,
    direction: Direction,
    mechanism: tuple[int, ...],
    purview: tuple[int, ...],
    repertoire: Any,
    mechanism_measure: Any,
    selection: Selection,
) -> Any:
    """Evaluate the selected partitions in full and check them against the tables.

    Returns ``None``, with a ``RuntimeWarning``, if they disagree.
    """

    def evaluate(partition: Any) -> Any:
        return evaluate_partition(
            system,
            direction,
            mechanism,
            purview,
            partition,
            repertoire=repertoire,
            state=specified_state,
            mechanism_measure=mechanism_measure,
        )

    if selection.symbolic_ties is not None:
        # The certificate promises bit-for-bit intact products. A tolerance
        # here could turn a positive loss into a family of exact zeros.
        winner = evaluate(selection.ties[0])
        for checked in (winner, *(evaluate(p) for p in selection.nearest)):
            # numerics: exact — verify the promised zero loss before sharing evidence.
            if float(checked.signed_phi) != 0.0 or not np.array_equal(
                checked.partitioned_repertoire, winner.repertoire
            ):
                warnings.warn(
                    "The factor tables certify an unchanged probability "
                    f"over {checked.partition}, but evaluating the partition "
                    "disagrees. Searching partitions one at a time instead. "
                    "Please report this.",
                    RuntimeWarning,
                    stacklevel=2,
                )
                return None
        winner.set_partition_ties(PartitionTieSequence(winner, selection.symbolic_ties))
        if winner.normalized_phi is not None:
            winner.partition_margin = 0.0
        return winner

    ties = tuple(evaluate(partition) for partition in selection.ties)
    for tied, expected in zip(ties, selection.signed_phi, strict=True):
        # numerics: exact — self-check of the tables at a fixed tolerance.
        if not math.isclose(
            float(tied.signed_phi), expected, rel_tol=1e-11, abs_tol=1e-11
        ):
            warnings.warn(
                "The factor tables give integrated information "
                f"{expected!r} over {tied.partition}, but evaluating the "
                f"partition gives {float(tied.signed_phi)!r}. Searching "
                "partitions one at a time instead; please report this.",
                RuntimeWarning,
                stacklevel=2,
            )
            return None
    for tie in ties:
        tie.set_partition_ties(ties)
    winner = ties[0]
    if selection.complete and len(ties) > 1 and _strategy()[0] == "NORMALIZED_PHI":
        # A second surviving minimum already proves the margin is zero.
        winner.partition_margin = 0.0
    elif selection.nearest and winner.normalized_phi is not None:
        # All selected ties have already been evaluated and checked.
        replay = scores.Replay(
            system,
            {direction: tuple(specified_state.state)},
            pair=(mechanism, purview),
            selectivity=winner.selectivity,
        )
        winner.partition_margin = replay.margin(
            winner, (evaluate(p) for p in selection.nearest)
        )
    return winner


def _same_cause_factors(
    system: Any,
    direction: Direction,
    mechanism: tuple[int, ...],
    purview: tuple[int, ...],
    specified_states: Sequence[StateSpecification],
) -> bool:
    """Whether the tied cause states have the same factors under every partition.

    If changing an input leaves every target's probability unchanged for every
    setting of the other inputs, it still does when any of the inputs are fixed or
    averaged. Only a large binary pair under the exact search is tested. The caller
    compares the selectivity and the unpartitioned probability separately.
    """
    if (
        direction != Direction.CAUSE
        or len(specified_states) < 2
        or not _mask_mip.supports(len(purview), len(mechanism))
        or config.formalism.iit.mip_search != "EXACT"
        or any(size != 2 for size in system.substrate.factored_tpm.alphabet_sizes)
    ):
        return False
    first = tuple(specified_states[0].state)
    varying = {
        unit
        for i, unit in enumerate(purview)
        if any(spec.state[i] != first[i] for spec in specified_states)
    }
    tables = _kernels.factor_tables(system)
    for unit in mechanism:
        if unit in tables.cause_tails:
            return False
        likelihood = tables.cause_likelihood(unit)
        exact = tables.cause_counts.get(unit)
        if system.external_indices and unit not in tables.cause_counts:
            exact = scores.background_counts(system, unit, tables.cause_inputs[unit])
            tables.cause_counts[unit] = exact
        for axis, source in enumerate(tables.cause_inputs[unit]):
            if source in varying:
                slices = np.moveaxis(likelihood, axis, 0)
                if not np.array_equal(slices[0], slices[1]):
                    return False
                if exact is not None:
                    counts = np.moveaxis(exact[0], axis, 0)
                    if not np.array_equal(counts[0], counts[1]):
                        return False
    return True


def shared_zero_selection(
    system: Any,
    direction: Direction,
    mechanism: tuple[int, ...],
    purview: tuple[int, ...],
    specified_states: Sequence[StateSpecification],
    repertoire: Any,
) -> Selection | None:
    """Return one selection with φ = 0 for all tied specified states, or ``None``.

    It holds only if every factor, the selectivity and the unpartitioned
    probability are identical for all the states. Each state and its ties are still
    evaluated separately.
    """
    if not _same_cause_factors(system, direction, mechanism, purview, specified_states):
        return None
    first = tuple(specified_states[0].state)
    # State ties are ordinarily approximate. Here even one differing bit
    # in either scalar can move a partition across a selection boundary.
    rep = np.asarray(repertoire).squeeze()
    probability = ra.checked_forward_probability(
        system, direction, mechanism, purview, first
    )
    for spec in specified_states[1:]:
        state = tuple(spec.state)
        if (
            float(rep[state]) != float(rep[first])
            or ra.checked_forward_probability(
                system, direction, mechanism, purview, state
            )
            != probability
        ):
            return None
    selection = find_minimum_partition(
        system, direction, mechanism, purview, first, repertoire
    )
    if selection is not None and (
        selection.symbolic_ties is not None
        # numerics: exact — only reuse a literal zero from a stopped search.
        or (not selection.complete and selection.signed_phi == (0.0,))
    ):
        return selection
    return None


def find_mip(
    system: Any,
    specified_state: Any,
    direction: Direction,
    mechanism: tuple[int, ...],
    purview: tuple[int, ...],
    repertoire: Any,
    mechanism_measure: Any,
    *,
    selection: Selection | None = None,
) -> Any:
    """Find the minimum partition for one specified state from factor tables.

    The counterpart of
    :func:`pyphi.formalism.queries._find_mip_single_state` for pairs that
    :func:`applicable` accepts. The search decides which partitions are
    selected; each selected partition is then evaluated by
    :func:`pyphi.formalism.queries.evaluate_partition`, so the returned
    analysis and its ties hold the same values as the general search
    returns.

    Parameters
    ----------
    system : pyphi.system.System
        The system.
    specified_state : StateSpecification
        The specified state of the purview.
    direction : Direction
        ``CAUSE`` or ``EFFECT``.
    mechanism, purview : tuple[int, ...]
        The mechanism and the purview.
    repertoire : numpy.ndarray
        The cause or effect repertoire of the mechanism over the purview.
    mechanism_measure : callable
        The measure of the difference a partition makes.
    selection : Selection or None, optional
        A selection already proved to hold for every specified state in
        this query.

    Returns
    -------
    RepertoireIrreducibilityAnalysis or None
        The analysis of the minimum partition, or ``None`` if the search
        cannot decide (see :func:`find_minimum_partition`) or disagrees with
        an evaluated partition, in which case the caller runs the general
        search.
    """
    if selection is None:
        selection = find_minimum_partition(
            system,
            direction,
            mechanism,
            purview,
            tuple(specified_state.state),
            repertoire,
        )
        if selection is None:
            return None
    return _evaluate_selection(
        system,
        specified_state,
        direction,
        mechanism,
        purview,
        repertoire,
        mechanism_measure,
        selection,
    )


# ---- deferred purview evaluation for find_mice ----

_DEFERRED_PURVIEW_LEADERS = frozenset({"PHI", "NORMALIZED_PHI", "SIGNED_NORMALIZED_PHI"})


def _strategy_tuple(strategy: str | Sequence[str]) -> tuple[str, ...]:
    return (strategy,) if isinstance(strategy, str) else tuple(strategy)


def _supported_purview_strategy(strategy: tuple[str, ...]) -> bool:
    """Whether the table search can apply a purview tie-resolution rule."""
    return (
        bool(strategy)
        and strategy[0] in _DEFERRED_PURVIEW_LEADERS
        and set(strategy) <= _SUPPORTED_STRATEGIES
    )


def certifies_zeros() -> bool:
    """Whether a partition that changes nothing proves φ = 0 for a purview.

    It does if the configured minimum over all joint partitions compares φ or
    normalized φ first. The purview can then be left out of the search, provided
    that the purviews are ranked so that a positive φ always beats zero. Both
    conditions are tested.
    """
    iit = config.formalism.iit
    purview = _strategy_tuple(iit.purview_tie_resolution)
    return (
        iit.version in ("IIT_4_0_2023", "IIT_4_0_2026")
        and config_uses_fast_mechanism_kernel()
        and _strategy()[:1] in (("NORMALIZED_PHI",), ("PHI",))
        and _supported_purview_strategy(purview)
        # SIGNED_NORMALIZED_PHI can tie a small positive value with zero.
        and purview[0] in resolve_ties.POSITIVE_BEATS_ZERO
    )


@dataclass(frozen=True, slots=True)
class _PendingState:
    """The φ of one specified state, before any analysis object is built."""

    specified_state: Any
    pending: _PendingSelection
    purview: tuple[int, ...]

    @property
    def phi(self) -> float:
        return self.pending.phi

    @property
    def normalized_phi(self) -> float:
        return self.pending.normalized_phi

    @property
    def signed_normalized_phi(self) -> float:
        return self.pending.signed_normalized_phi

    @property
    def partition(self) -> JointPartition:
        return self.pending.winner_partition


@dataclass(frozen=True, slots=True)
class _PendingPurview:
    """The φ of one candidate purview, before any analysis object is built."""

    purview: tuple[int, ...]
    repertoire: Any
    states: tuple[_PendingState, ...]
    best_state: _PendingState

    @property
    def phi(self) -> float:
        return self.best_state.phi

    @property
    def normalized_phi(self) -> float:
        return self.best_state.normalized_phi

    @property
    def signed_normalized_phi(self) -> float:
        return self.best_state.signed_normalized_phi

    @property
    def partition(self) -> JointPartition:
        return self.best_state.partition


def _strategy_value(entry: Any, key_name: str) -> float:
    if key_name == "PHI":
        return float(entry.phi)
    if key_name == "NORMALIZED_PHI":
        return float(entry.normalized_phi)
    signed = getattr(entry, "signed_normalized_phi", None)
    return float(entry.normalized_phi if signed is None else signed)


def _materialize_pending_purview(
    system: Any,
    direction: Direction,
    mechanism: tuple[int, ...],
    entry: _PendingPurview,
    mechanism_measure: Any,
    mice_class: Any,
    tolerance: float,
) -> Any:
    """Build the full analysis of a candidate purview that may win."""
    from pyphi.formalism.queries import find_mip as general_find_mip

    state_strategy = _strategy_tuple(config.formalism.iit.state_tie_resolution)
    surviving = {id(s) for s in resolve_ties.states(entry.states)}
    leader = state_strategy[0] if state_strategy else "NONE"
    if leader in _DEFERRED_PURVIEW_LEADERS:
        extremum = max(_strategy_value(s, leader) for s in entry.states)
        margin = 10.0 * tolerance * max(1.0, abs(extremum))
        to_eval = [
            s
            for s in entry.states
            if id(s) in surviving or abs(_strategy_value(s, leader) - extremum) <= margin
        ]
    else:
        to_eval = list(entry.states)

    mips = []
    for state_entry in to_eval:
        selection = state_entry.pending.to_selection()
        ria = (
            None
            if selection is None
            else _evaluate_selection(
                system,
                state_entry.specified_state,
                direction,
                mechanism,
                entry.purview,
                entry.repertoire,
                mechanism_measure,
                selection,
            )
        )
        if ria is None:
            # Self-check disagreed or beyond() declined: fall back cleanly.
            return mice_class(
                general_find_mip(system, direction, mechanism, entry.purview)
            )
        mips.append(ria)

    ties = tuple(resolve_ties.states(mips))
    for tie in ties:
        tie.set_state_ties(ties)
    return mice_class(ties[0])


def _verified_rival_phi(
    system: Any,
    direction: Direction,
    mechanism: tuple[int, ...],
    entry: _PendingPurview,
    mechanism_measure: Any,
) -> float:
    """Return the φ of a losing purview, evaluated in full."""
    from pyphi.formalism.queries import find_mip as general_find_mip

    best = entry.best_state
    ria = evaluate_partition(
        system,
        direction,
        mechanism,
        entry.purview,
        best.partition,
        repertoire=entry.repertoire,
        state=best.specified_state,
        mechanism_measure=mechanism_measure,
    )
    # numerics: exact — fast-path parity check against general_find_mip.
    if not math.isclose(
        float(ria.signed_phi), best.pending.signed_phi_0, rel_tol=1e-11, abs_tol=1e-11
    ):
        return float(general_find_mip(system, direction, mechanism, entry.purview).phi)
    return float(ria.phi)


def _total_cut_phi_upper_bound(
    selectivity: float,
    probability: float,
    p_total: float,
    k_max: float,
) -> tuple[float, float]:
    """Bound φ over a purview from above by φ over its complete cut.

    The complete cut ``{(M, ∅), (∅, Z)}`` severs every connection, so its maximum
    possible φ, ``k_max``, is the largest of all partitions. The minimum partition
    has at most its normalized φ (or at most its φ, if φ is compared first), and
    therefore at most its φ, up to ``k_max`` times the tolerance for ties.

    Returns φ over the complete cut and ``k_max``. The bound is infinite if a
    probability is too small to rely on.
    """
    if not (
        p_total >= ra._SMALLEST_NORMAL
        and probability >= ra._SMALLEST_NORMAL
        and math.isfinite(selectivity)
        and selectivity > 0.0
        and math.isfinite(probability)
        # Each cut averages over at most 2**k_max assignments, including
        # the intact one. Only prune if even this lower bound is safely
        # normal. Two normal endpoints can hide a subnormal partial cut.
        and math.log2(probability) - k_max >= _MIN_CUT_LOG2
    ):
        return math.inf, 0.0
    phi_total = max(
        0.0, selectivity * pointwise_mutual_information(probability, p_total)
    )
    return phi_total, k_max


@dataclass(frozen=True, slots=True)
class _PreparedState:
    """One specified state, with its selectivity and forward probability."""

    specified_state: Any
    selectivity: float
    probability: float


@dataclass(frozen=True, slots=True)
class _DeferredCauseStates:
    """A large family of tied cause states, kept as arrays until it is needed."""

    forward: np.ndarray
    unconstrained: np.ndarray
    maxima: ra._StateMaxima
    selectivities: np.ndarray
    probabilities: np.ndarray

    def __len__(self) -> int:
        return len(self.probabilities)

    def materialize(
        self, purview: tuple[int, ...], labels: Any
    ) -> tuple[_PreparedState, ...]:
        """Return every state of the family."""
        ties = ra._specification_from_maxima(
            Direction.CAUSE, purview, self.forward, self.unconstrained, self.maxima
        ).ties
        if labels is not None:
            for tie in ties:
                tie.unit_labels = labels
        return tuple(
            _PreparedState(tie, float(s), float(p))
            for tie, s, p in zip(
                ties, self.selectivities, self.probabilities, strict=True
            )
        )


@dataclass(frozen=True, slots=True)
class _PreparedPurview:
    """One candidate purview, with its specified states and an upper bound on its φ."""

    orig_idx: int
    purview: tuple[int, ...]
    upper_bound: float
    max_k: float
    repertoire: Any = None
    states: tuple[_PreparedState, ...] | _DeferredCauseStates | None = None


def _purview_repertoires(
    system: Any,
    direction: Direction,
    mechanism: tuple[int, ...],
    purview: tuple[int, ...],
    *,
    composite: CompositeMeasure | None,
    effect_pair: _effect_purviews.EffectPair | None,
    use_compact: bool,
    cause_forward: _cause_purviews.ForwardCause | None = None,
) -> tuple[Any, Any, Any | None]:
    """Return selectivity, forward and unconstrained arrays for a purview."""
    fwd: Any = None
    ue: Any = None
    if composite is not None and direction == Direction.EFFECT:
        if effect_pair is not None:
            rep, ue = effect_pair(purview)
        elif use_compact:
            rep = ra.compact_effect_repertoire(system, mechanism, purview)
            ue = ra.compact_unconstrained_forward_effect_repertoire(
                system, mechanism, purview
            )
        else:
            rep = ra.effect_repertoire(system, mechanism, purview)
            ue = ra.unconstrained_forward_effect_repertoire(system, mechanism, purview)
        fwd = rep
    elif composite is not None and direction == Direction.CAUSE:
        if use_compact:
            fwd, rep, ue = ra.compact_cause_repertoire_bundle(system, mechanism, purview)
            if np.all(rep == 0):
                ue = None
        else:
            fwd = (
                cause_forward(purview)
                if cause_forward is not None
                else ra.forward_cause_repertoire(system, mechanism, purview, None)
            )
            total = float(fwd.sum())
            if total >= ra._SMALLEST_NORMAL * fwd.size:
                rep = ra._freeze(fwd / total)
                ue = ra._freeze(np.full(fwd.shape, total / fwd.size))
            else:
                rep = ra.cause_repertoire(system, mechanism, purview)
                fwd = None
    else:
        rep = (
            ra.compact_repertoire(system, direction, mechanism, purview)
            if len(system.substrate.factored_tpm.alphabet_sizes)
            > ra._MAX_REPERTOIRE_SUBSTRATE_SIZE
            else ra.repertoire(system, direction, mechanism, purview)
        )
    return rep, fwd, ue


# GID is pointwise. Concatenating small rows amortizes the cost of the
# logarithms and masks without coupling their state searches. At most 4,096
# entries per operand, independent of the number of candidate purviews.
_GID_BATCH_ROWS = 16
_GID_ROW_STATES = 256
type _GIDRow = tuple[tuple[int, ...], np.ndarray, np.ndarray, np.ndarray]
_DEFER_CAUSE_TIES = 8
type _PurviewSpecification = tuple[
    np.ndarray,
    np.ndarray | None,
    tuple[StateSpecification, ...] | _DeferredCauseStates | None,
]


def _gid_states(
    direction: Direction,
    purview: tuple[int, ...],
    rep: np.ndarray,
    fwd: np.ndarray,
    ue: np.ndarray,
    values: np.ndarray,
    search: extensions.Search | None = None,
) -> tuple[StateSpecification, ...] | _DeferredCauseStates:
    """Return the specified states that tie for one purview.

    A large family of cause states is kept as arrays, provided that none of its
    probabilities is subnormal.
    """
    maxima = ra._state_maxima(values)
    if search is not None:
        search.record(purview, rep, fwd, ue, values, maxima)
    indices = maxima.indices
    if direction == Direction.CAUSE and len(indices) >= _DEFER_CAUSE_TIES:
        probabilities = fwd.ravel(order="F")[indices]
        if probabilities.min() >= ra._SMALLEST_NORMAL:
            return _DeferredCauseStates(
                fwd, ue, maxima, rep.ravel(order="F")[indices], probabilities
            )
    return ra._specification_from_maxima(direction, purview, fwd, ue, maxima).ties


def _gid_specifications(
    direction: Direction,
    rows: list[_GIDRow],
    search: extensions.Search | None = None,
) -> Iterator[_PurviewSpecification]:
    """Yield the specified states of several small purviews, scored together."""
    if len(rows) == 1:
        _, rep, fwd, ue = rows[0]
        scores = generalized_intrinsic_difference(fwd, ue, rep).ravel()
    else:
        _, selectivity, forward, unconstrained = zip(*rows, strict=True)
        scores = generalized_intrinsic_difference(
            np.concatenate(forward, axis=None),
            np.concatenate(unconstrained, axis=None),
            np.concatenate(selectivity, axis=None),
        )
    offset = 0
    for purview, rep, fwd, ue in rows:
        stop = offset + rep.size
        values = scores[offset:stop].reshape(rep.shape)
        yield (
            rep,
            fwd,
            _gid_states(direction, purview, rep, fwd, ue, values, search),
        )
        offset = stop


def _purview_specifications(
    system: Any,
    direction: Direction,
    mechanism: tuple[int, ...],
    purviews: Iterable[tuple[int, ...]],
    *,
    composite: CompositeMeasure | None,
    specification_measure: Any,
    effect_pair: _effect_purviews.EffectPair | None,
    use_compact: bool,
    cause_forward: _cause_purviews.ForwardCause | None,
    search: extensions.Search | None = None,
) -> Iterator[_PurviewSpecification]:
    """Yield each purview's repertoire, forward probabilities and specified states."""
    pending: list[_GIDRow] = []
    for purview in purviews:
        rep, fwd, ue = _purview_repertoires(
            system,
            direction,
            mechanism,
            purview,
            composite=composite,
            effect_pair=effect_pair,
            use_compact=use_compact,
            cause_forward=cause_forward,
        )
        if (
            composite is generalized_intrinsic_difference
            and ue is not None
            and rep.size <= _GID_ROW_STATES
            and rep.shape == fwd.shape == ue.shape
            and (direction != Direction.CAUSE or ue.item(0) >= ra._SMALLEST_NORMAL)
        ):
            pending.append((purview, rep, fwd, ue))
            if len(pending) == _GID_BATCH_ROWS:
                yield from _gid_specifications(direction, pending, search)
                pending.clear()
            continue

        if pending:
            yield from _gid_specifications(direction, pending, search)
            pending.clear()
        if (
            composite is not None
            and composite is generalized_intrinsic_difference
            and (direction == Direction.CAUSE or search is not None)
            and ue is not None
            and rep.shape == fwd.shape == ue.shape
        ):
            values = ra._composite_specification_values(
                direction, rep, fwd, ue, composite
            )
            states = _gid_states(direction, purview, rep, fwd, ue, values, search)
        elif composite is not None and ue is not None:
            states = ra.intrinsic_specification_from_repertoires(
                direction, purview, rep, fwd, ue, specification_measure=composite
            ).ties
        elif direction == Direction.CAUSE and np.all(rep == 0):
            states = None
        else:
            states = system.intrinsic_specification(
                direction,
                mechanism,
                purview,
                specification_measure=specification_measure,
            ).ties
        yield rep, fwd, states
    if pending:
        yield from _gid_specifications(direction, pending, search)


def _prepare_purviews(
    system: Any,
    direction: Direction,
    mechanism: tuple[int, ...],
    purviews: Sequence[tuple[int, ...]],
    mechanism_measure: Any,
    specification_measure: Any,
    *,
    compute_bounds: bool,
    search: extensions.Search | None = None,
    indices: Sequence[int] | None = None,
) -> list[_PreparedPurview]:
    """Compute each purview's repertoire, specified states and upper bound on φ.

    With ``compute_bounds``, the purviews are returned in decreasing order of the
    bound.
    """
    tables = _kernels.factor_tables(system)
    all_sizes = tables.alphabet_sizes
    binary = all(size == 2 for size in all_sizes)
    composite = (
        cast(CompositeMeasure, specification_measure)
        if satisfies_composite_measure(specification_measure)
        else None
    )
    base_applicable = (
        _kernels.enabled()
        and _kernels.supports(system)
        and _configuration_is_reproduced(mechanism_measure)
        and _is_ascending_within(mechanism, system)
    )
    if base_applicable:
        system_nodes = frozenset(system.unit_indices)
        n_mech = len(mechanism)
        applicable_flags = [
            bool(purview)
            and all(purview[i] < purview[i + 1] for i in range(len(purview) - 1))
            and system_nodes.issuperset(purview)
            and (
                _joint_partitions(n_mech, len(purview)) <= MAX_TABULATED_PARTITIONS
                or _may_search(direction, n_mech, len(purview), binary=binary)
            )
            for purview in purviews
        ]
    else:
        applicable_flags = [False] * len(purviews)
    applicable_purviews = [
        p for p, ok in zip(purviews, applicable_flags, strict=True) if ok
    ]
    use_compact = len(all_sizes) > ra._MAX_REPERTOIRE_SUBSTRATE_SIZE
    effect_pair = cause_forward = None
    if composite is not None and not use_compact and len(applicable_purviews) > 1:
        if direction == Direction.EFFECT:
            effect_pair = _effect_purviews.by_purview(
                system, mechanism, applicable_purviews
            )
        else:
            cause_forward = _cause_purviews.by_purview(
                system, mechanism, applicable_purviews
            )

    cause_p_total = (
        math.prod(tables.unconstrained_cause(m) for m in mechanism)
        if compute_bounds and direction == Direction.CAUSE and applicable_purviews
        else 0.0
    )
    effect_unconstrained = (
        {u: tables.unconstrained_effect(u) for p in applicable_purviews for u in p}
        if compute_bounds and direction == Direction.EFFECT
        else {}
    )

    specifications = _purview_specifications(
        system,
        direction,
        mechanism,
        applicable_purviews,
        composite=composite,
        specification_measure=specification_measure,
        effect_pair=effect_pair,
        use_compact=use_compact,
        cause_forward=cause_forward,
        search=search,
    )
    prepared: list[_PreparedPurview] = []
    for i, (purview, is_applicable) in enumerate(
        zip(purviews, applicable_flags, strict=True)
    ):
        orig_idx = i if indices is None else indices[i]
        if not is_applicable:
            prepared.append(_PreparedPurview(orig_idx, purview, math.inf, 0.0))
            continue

        rep, fwd, spec_states = next(specifications)
        if spec_states is None:
            prepared.append(
                _PreparedPurview(
                    orig_idx, purview, math.inf, 0.0, rep, () if use_compact else None
                )
            )
            continue

        if compute_bounds:
            k_max = (
                float(len(mechanism) * len(purview))
                if binary
                else extensions.cut_capacity(direction, mechanism, purview, all_sizes)
            )
        else:
            k_max = 0.0

        ub = 0.0 if compute_bounds else math.inf
        max_k = 0.0
        if isinstance(spec_states, _DeferredCauseStates):
            if compute_bounds:
                # The complete cause cut has the same probability at every
                # state. Only exactly equal input pairs share a bound.
                pairs = zip(
                    spec_states.selectivities.tolist(),
                    spec_states.probabilities.tolist(),
                    strict=True,
                )
                for selectivity, probability in dict.fromkeys(pairs):
                    phi_tot, state_k = _total_cut_phi_upper_bound(
                        selectivity, probability, cause_p_total, k_max
                    )
                    ub = max(ub, phi_tot)
                    max_k = max(max_k, state_k)
            prepared.append(
                _PreparedPurview(orig_idx, purview, ub, max_k, rep, spec_states)
            )
            continue

        labels = system.unit_labels
        if labels is not None:
            for tied in spec_states:
                if hasattr(tied, "unit_labels") and tied.unit_labels is None:
                    tied.unit_labels = labels

        rep_sq = np.asarray(rep).squeeze()
        fwd_sq = None if fwd is None else np.asarray(fwd).squeeze()
        states: list[_PreparedState] = []
        for spec_state in spec_states:
            state = tuple(spec_state.state)
            selectivity = float(rep_sq[state])
            # Check tiny intact products before pruning or ranking any purview.
            probability = None if fwd_sq is None else float(fwd_sq[state])
            if probability is None or probability < ra._SMALLEST_NORMAL:
                probability = float(
                    ra.checked_forward_probability(
                        system, direction, mechanism, purview, state
                    )
                )
            states.append(_PreparedState(spec_state, selectivity, probability))
            if compute_bounds:
                p_total = (
                    cause_p_total
                    if direction == Direction.CAUSE
                    else math.prod(
                        float(effect_unconstrained[u][s])
                        for u, s in zip(purview, state, strict=True)
                    )
                )
                phi_tot, state_k = _total_cut_phi_upper_bound(
                    selectivity, probability, p_total, k_max
                )
                ub = max(ub, phi_tot)
                max_k = max(max_k, state_k)
        prepared.append(
            _PreparedPurview(orig_idx, purview, ub, max_k, rep, tuple(states))
        )

    if compute_bounds:
        prepared.sort(key=lambda item: item.upper_bound, reverse=True)
    return prepared


_PRUNED_PURVIEW: Any = object()


def _score_prepared_purview(
    system: Any,
    direction: Direction,
    mechanism: tuple[int, ...],
    item: _PreparedPurview,
    mice_class: Any,
    *,
    phi_cutoff: float | None = None,
    core_positions: tuple[int, ...] | None = None,
) -> Any:
    """Compute φ over one candidate purview from the tables or by the general search.

    Returns ``_PRUNED_PURVIEW`` if φ is proved to be below ``phi_cutoff`` for every
    specified state.
    """
    from pyphi.formalism.queries import find_mip as general_find_mip

    purview = item.purview
    states = item.states
    if isinstance(states, _DeferredCauseStates):
        states = states.materialize(purview, system.unit_labels)
    if states == ():
        from pyphi import utils as _utils
        from pyphi.models import NullResultReason
        from pyphi.models import _null_ria

        return mice_class(
            _null_ria(
                direction,
                mechanism,
                purview,
                reasons=(NullResultReason.UNREACHABLE_STATE,),
                unit_labels=system.unit_labels,
                mechanism_state=_utils.state_of(mechanism, system.state),
            )
        )
    if states is None:
        return mice_class(general_find_mip(system, direction, mechanism, purview))
    tables = _kernels.factor_tables(system)
    all_sizes = tables.alphabet_sizes
    sources = mechanism if direction == Direction.EFFECT else purview
    source_sizes = (
        None
        if all(size == 2 for size in all_sizes)
        else tuple(all_sizes[i] for i in sources)
    )
    # In CAUSE, unlinked purview units do not enter any exact rational factor,
    # so tied states that agree on the linked core share one MIP search.
    seen_core: (
        dict[tuple[tuple[int, ...], float, float], tuple[np.ndarray, Any]] | None
    ) = (
        {}
        if direction == Direction.CAUSE
        and core_positions is not None
        and len(states) > 1
        else None
    )
    pending_states: list[_PendingState] = []
    for ps in states:
        state = tuple(ps.specified_state.state)
        vals = MechanismFactors(
            factors=tables.intact_factors(direction, mechanism, purview, state),
            selectivity=ps.selectivity,
            probability=ps.probability,
            source_sizes=source_sizes,
        )
        core_key: tuple[tuple[int, ...], float, float] | None = None
        if seen_core is not None and core_positions is not None:
            core_key = (
                tuple(state[p] for p in core_positions),
                ps.selectivity,
                ps.probability,
            )
            cached = seen_core.get(core_key)
            if cached is not None and np.array_equal(vals.factors, cached[0]):
                if cached[1] is not _PRUNED_PURVIEW:
                    pending_states.append(
                        _PendingState(ps.specified_state, cached[1], purview)
                    )
                continue
        try:
            pending = _select_pending(
                system,
                direction,
                mechanism,
                purview,
                state,
                item.repertoire,
                values=vals,
                phi_cutoff=phi_cutoff,
                compare_states=len(states) > 1,
            )
        except _separable_mip.BelowCutoff:
            if seen_core is not None and core_key is not None:
                seen_core[core_key] = (vals.factors, _PRUNED_PURVIEW)
            continue
        if pending is None:
            return mice_class(general_find_mip(system, direction, mechanism, purview))
        if seen_core is not None and core_key is not None:
            seen_core[core_key] = (vals.factors, pending)
        pending_states.append(_PendingState(ps.specified_state, pending, purview))
        # Keep the same cutoff and selection as the first prepared state.
        # Every tied state still enters the state and purview comparisons.
        if (
            len(states) > 1
            and ps is states[0]
            # Even a positive loss within tolerance needs its own search.
            and pending.signed_phi_0 == 0.0
            and all(
                other.selectivity == ps.selectivity
                and other.probability == ps.probability
                for other in states[1:]
            )
            and _same_cause_factors(
                system,
                direction,
                mechanism,
                purview,
                tuple(other.specified_state for other in states),
            )
        ):
            pending_states.extend(
                _PendingState(other.specified_state, pending, purview)
                for other in states[1:]
            )
            break
    if not pending_states:
        return _PRUNED_PURVIEW
    best_state = next(iter(resolve_ties.states(pending_states)))
    return _PendingPurview(
        purview=purview,
        repertoire=item.repertoire,
        states=tuple(pending_states),
        best_state=best_state,
    )


def _score_purviews(
    system: Any,
    direction: Direction,
    mechanism: tuple[int, ...],
    purviews: Sequence[tuple[int, ...]],
    mechanism_measure: Any,
    specification_measure: Any,
    mice_class: Any,
    *,
    purview_leader: str,
    state_leader: str,
    tolerance: float,
    guard: float,
    show_progress: bool,
) -> list[Any]:
    """Compute φ over the purviews that could win or be the runner-up.

    They are returned in their original order. A purview is skipped only if an
    upper bound on its φ is below the second-largest φ found so far, so the margin
    between these purviews stays exact.
    """
    mip_leader = _strategy()[0]
    ranks_phi = purview_leader == "PHI" and mip_leader in ("NORMALIZED_PHI", "PHI")
    can_prune_by_total = ranks_phi and len(purviews) > 2
    sizes = system.substrate.factored_tpm.alphabet_sizes
    search = None
    if (
        ranks_phi
        # Even with only two purviews, cause states can share a search.
        and len(purviews) >= (2 if direction == Direction.CAUSE else 3)
        and config.formalism.iit.mip_search == "EXACT"
        and specification_measure is generalized_intrinsic_difference
        and _configuration_is_reproduced(mechanism_measure)
        and _is_ascending_within(mechanism, system)
    ):
        families = _dependence.purview_extensions(system, direction, mechanism, purviews)
        if families:
            search = extensions.Search(
                direction,
                mechanism,
                sizes,
                purviews,
                families,
                state_leader=state_leader,
                tolerance=tolerance,
                guard=guard,
            )

    def prepare(indices: Sequence[int] | None = None) -> list[_PreparedPurview]:
        return _prepare_purviews(
            system,
            direction,
            mechanism,
            purviews if indices is None else [purviews[i] for i in indices],
            mechanism_measure,
            specification_measure,
            compute_bounds=can_prune_by_total,
            search=search,
            indices=indices,
        )

    iterable: Iterable[_PreparedPurview] = (
        prepare()
        if search is None
        else (item for batch in search.batches() for item in prepare(batch))
    )
    if show_progress:
        # Pruned extensions are never yielded, so their count is unknown.
        total = len(purviews) if search is None else None
        iterable = tqdm(iterable, total=total, desc="Evaluating purviews")

    # Pass 1: score candidate purviews without materializing partitions or
    # running beyond()/evaluate_partition, pruning purviews whose exact
    # total-cut or extension bound sits below the current second-best φ.
    scored: list[tuple[int, Any]] = []
    top1_phi = -math.inf
    top2_phi = -math.inf
    top2_floor = -math.inf
    for item in iterable:
        phi_cutoff: float | None = None
        if can_prune_by_total and top2_phi > -math.inf:
            if math.isfinite(item.upper_bound):
                pad = max((10.0 + item.max_k) * tolerance, 1e-9) * max(
                    1.0, abs(item.upper_bound)
                )
                if item.upper_bound + pad < top2_floor:
                    if search is not None:
                        search.bounds[item.orig_idx] = item.upper_bound + pad
                    continue
            if (
                item.states is not None
                and (len(item.states) == 1 or state_leader == "PHI")
                and top2_floor > 0.0
            ):
                phi_cutoff = top2_floor
        entry = _score_prepared_purview(
            system,
            direction,
            mechanism,
            item,
            mice_class,
            phi_cutoff=phi_cutoff,
            core_positions=search.core_positions(item.orig_idx) if search else None,
        )
        if entry is _PRUNED_PURVIEW:
            if search is not None and phi_cutoff is not None:
                search.bounds[item.orig_idx] = phi_cutoff
            continue
        if search is not None and isinstance(entry, _PendingPurview):
            # Include every state in the specification tie, even if a later
            # tie rule preferred a slightly smaller φ. Any missing states
            # were individually proved below the cutoff.
            # numerics: exact — enclose all raw losses, including near ties.
            maximum = max(s.phi for s in entry.states)
            # numerics: exact — include the upper bound on unscored states.
            search.bounds[item.orig_idx] = max(phi_cutoff or 0.0, maximum)
        scored.append((item.orig_idx, entry))
        phi_val = float(entry.phi)
        # numerics: exact — running top-2 bound for conservative cutoff.
        if phi_val > top1_phi:
            top2_phi = top1_phi
            top1_phi = phi_val
        # numerics: exact — running top-2 bound for conservative cutoff.
        elif phi_val > top2_phi:
            top2_phi = phi_val
        if top2_phi > -math.inf:
            top2_floor = top2_phi - 10.0 * tolerance * max(1.0, abs(top2_phi)) - guard
            if search is not None:
                search.floor = top2_floor

    # Restore original purview enumeration order before tie resolution.
    scored.sort(key=lambda pair: pair[0])
    return [entry for _, entry in scored]


def find_mice_from_tables(
    system: Any,
    direction: Direction,
    mechanism: tuple[int, ...],
    purviews: Sequence[tuple[int, ...]],
    *,
    mice_class: Any,
    no_purviews: Any,
    show_progress: bool = False,
    skipped_zeros: bool = False,
) -> Any | None:
    """Find the candidate purview with the largest φ from the factor tables.

    This is the maximally irreducible cause or effect of the mechanism (Albantakis
    et al. 2023, Eq. 45).

    Parameters
    ----------
    system : pyphi.system.System
        The system.
    direction : Direction
        ``CAUSE`` or ``EFFECT``.
    mechanism : tuple[int, ...]
        The mechanism.
    purviews : Sequence[tuple[int, ...]]
        The candidate purviews, in the order of the general search.
    mice_class : type
        The class of the result, a maximally irreducible cause or effect.
    no_purviews : object
        The result if no purview is selected.
    show_progress : bool, optional
        Whether to show a progress bar.
    skipped_zeros : bool, optional
        Whether purviews that are certain to have φ = 0 were left out of
        ``purviews``. They still count as rivals in the purview margin.

    Returns
    -------
    MaximallyIrreducibleCauseOrEffect or None
        The result, or ``None`` if the configuration or the system is not one that
        the tables support. The caller then runs the general search.

    Notes
    -----
    A purview is skipped if its complete cut, or the units in it that the mechanism
    is connected to, show that its φ is below that of the runner-up. Only the
    purviews that may win, and a rival that may set the margin, are evaluated in
    full. The winner, its ties, the partition margin and the purview margin are the
    same as when each of ``purviews`` is evaluated in full. Some purviews are left
    out before this search
    (:func:`pyphi.formalism.iit4._dependence.candidate_purviews`).
    """
    from pyphi.formalism import FORMALISM_REGISTRY
    from pyphi.formalism.iit4.formalism import _resolve_mip_measures

    version = config.formalism.iit.version
    if version not in ("IIT_4_0_2023", "IIT_4_0_2026"):
        return None
    if not (_kernels.enabled() and _kernels.supports(system)):
        return None

    purview_strategy = _strategy_tuple(config.formalism.iit.purview_tie_resolution)
    state_strategy = _strategy_tuple(config.formalism.iit.state_tie_resolution)
    if not (
        _supported_purview_strategy(purview_strategy)
        and set(state_strategy) <= _SUPPORTED_STRATEGIES
    ):
        return None

    formalism = FORMALISM_REGISTRY[version]
    mechanism_measure, specification_measure = _resolve_mip_measures(
        formalism, None, None
    )
    if mechanism_measure is not generalized_intrinsic_difference:
        return None

    tolerance = 10.0 ** -int(config.numerics.precision)
    # A large input alphabet can change the summation order of both the
    # intact and cut probabilities. Allow for either purview moving.
    sizes = system.substrate.factored_tpm.alphabet_sizes
    guard = 0.0
    if any(size > 2 for size in sizes):
        targets = mechanism if direction == Direction.CAUSE else system.unit_indices
        guard = 2 * _score_roundoff(len(targets), sizes)
    entries = _score_purviews(
        system,
        direction,
        mechanism,
        purviews,
        mechanism_measure,
        specification_measure,
        mice_class,
        purview_leader=purview_strategy[0],
        state_leader=state_strategy[0] if state_strategy else "NONE",
        tolerance=tolerance,
        guard=guard,
        show_progress=show_progress,
    )

    # Pass 2: materialize every plausible winner before resolving ties.
    leader = purview_strategy[0]
    extremum = max(_strategy_value(e, leader) for e in entries)
    margin = 10.0 * tolerance * max(1.0, abs(extremum)) + guard
    surviving_ids = {id(e) for e in resolve_ties.purviews(entries, default=no_purviews)}

    materialized: dict[int, Any] = {}
    plausible_winners: list[Any] = []
    for idx, entry in enumerate(entries):
        if not isinstance(entry, _PendingPurview):
            materialized[idx] = entry
        if (
            id(entry) in surviving_ids
            or abs(_strategy_value(entry, leader) - extremum) <= margin
        ):
            if idx not in materialized:
                materialized[idx] = _materialize_pending_purview(
                    system,
                    direction,
                    mechanism,
                    entry,
                    mechanism_measure,
                    mice_class,
                    tolerance,
                )
            plausible_winners.append(materialized[idx])

    ties = tuple(resolve_ties.purviews(plausible_winners, default=no_purviews))
    for tie in ties:
        tie.set_purview_ties(ties)
    winner = ties[0]

    # Verify every unmaterialized rival that can set the exact margin.
    if _reports_purview_margin() and (len(purviews) > 1 or skipped_zeros):
        other_materialized = [m for m in materialized.values() if m is not winner]
        # numerics: exact — post-selection purview margin diagnostic.
        best_rival_phi = max(
            (float(m.phi) for m in other_materialized),
            default=0.0 if skipped_zeros else -math.inf,
        )
        unmaterialized = [
            entry
            for idx, entry in enumerate(entries)
            if idx not in materialized and isinstance(entry, _PendingPurview)
        ]
        if unmaterialized:
            # numerics: exact — post-selection purview margin diagnostic.
            top_rival = max(unmaterialized, key=lambda e: e.phi)
            # numerics: exact — post-selection purview margin diagnostic.
            if top_rival.phi + 10.0 * tolerance + guard >= best_rival_phi:
                rivals = [top_rival]
                if guard:
                    floor = top_rival.phi - guard
                    # numerics: exact — either rival may move under ordered means.
                    rivals = [e for e in unmaterialized if e.phi >= floor]
                for rival in rivals:
                    verified = _verified_rival_phi(
                        system, direction, mechanism, rival, mechanism_measure
                    )
                    # numerics: exact — post-selection purview margin diagnostic.
                    best_rival_phi = max(best_rival_phi, verified)
                    # numerics: exact — a nonpositive gap fixes the margin at zero.
                    if best_rival_phi >= winner.phi:
                        break
        # numerics: exact — post-selection purview margin diagnostic.
        winner.purview_margin = max(0.0, float(winner.phi) - best_rival_phi)
    return winner
