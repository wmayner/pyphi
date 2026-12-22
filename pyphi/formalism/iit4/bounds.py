"""Upper bounds for IIT 4.0 quantities.

Implements the published upper bounds from:

    Zaeemzadeh A, Tononi G. (2024). Upper bounds for integrated
    information. PLOS Computational Biology 20(8): e1012323.
    https://doi.org/10.1371/journal.pcbi.1012323

together with the ceiling on the intrinsic information ii(s) of Mayner et
al. (2026) that follows from its definition
(:func:`intrinsic_information_upper_bound`), the maximum possible φ
over a given partition of Marshall et al. (2023), Theorem 1
(:func:`system_partition_phi_upper_bound`), and the O(m²) single-sender
effect-perturbation chord bound on φₛ
(:func:`system_effect_perturbation_upper_bound`).

Unless a function takes ``alphabet_sizes``, its bound assumes binary
units. All bounds assume a conditionally independent TPM (the system is
realizable as a product of unit TPMs) and are derived for the IIT 4.0
intrinsic-difference family of measures. Each bound function returns an
:class:`UpperBound` carrying the value together with its certificate:
``certified=True`` means the bound is theorem-backed for arbitrary systems
satisfying its ``assumptions``; ``certified=False`` means it additionally
relies on a scenario assumption or an open conjecture, recorded in
``assumptions``.

The per-mechanism bounds hold at any selected partition. The tighter
``BY_ORDER`` and ``JOINT`` sums require exact minimization of effect loss
per severed potential connection, as described in
:func:`sum_phi_distinctions_upper_bound`.
The size-based system bound assumes that the selected partition does
not sever a self-connection. The bound for a given partition has no
such assumption.

The per-object bounds (:func:`distinction_phi_upper_bound`,
:func:`partition_phi_upper_bound`, :func:`system_phi_upper_bound`,
:func:`system_partition_phi_upper_bound`,
:func:`intrinsic_information_upper_bound`) accept ``alphabet_sizes`` for
units with any number of states: each severed connection then contributes
log₂ of the number of states of its source unit in place of one bit, and
n binary units' worth of states becomes ``Σ log₂ kᵢ``. The bounds on sums
over a structure are stated for binary units only.

Functions taking only ``n`` are pure combinatorics of the binary
formalism; the binary-units assumption is the caller's responsibility
there. :func:`report` validates it when given a
:class:`~pyphi.substrate.Substrate`.

Relation-level sums grow like ``2**(2**n)``. They are computed as exact
Python ints where possible; a value that is not integral is returned as a
float, and as ``math.inf`` (a valid ceiling) once it exceeds the float64
range, from ``n = 10`` for the general bound. The ``BY_ORDER`` and ``JOINT``
sums use the next integer if it gives a tighter ceiling.
"""

from __future__ import annotations

import math
import operator
import sys
from collections.abc import Callable
from collections.abc import Iterable
from collections.abc import Sequence
from dataclasses import dataclass
from fractions import Fraction
from typing import TYPE_CHECKING
from typing import Any

import numpy as np

from pyphi import combinatorics
from pyphi import utils
from pyphi.conf import config
from pyphi.exceptions import _reduce_exception
from pyphi.models.partitions import JointPartition
from pyphi.models.partitions import Part

if TYPE_CHECKING:
    from numpy.typing import NDArray

    from pyphi.substrate import Substrate

CITATION = (
    "Zaeemzadeh A, Tononi G. (2024). Upper bounds for integrated "
    "information. PLOS Comput Biol 20(8): e1012323."
)

_CORE_ASSUMPTIONS = ("binary units", "conditionally independent TPM")


@dataclass(frozen=True)
class UpperBound:
    """An upper bound on an IIT quantity, with its certificate.

    Attributes
    ----------
    value : float
        The bound. An exact ``int`` when the quantity is integral.
    certified : bool
        Whether the bound is a theorem that holds for every system
        satisfying ``assumptions``. A non-certified bound instead relies
        on a scenario assumption or an open conjecture, so it is not a
        valid pruning certificate.
    assumptions : tuple of str
        The assumptions under which the bound holds.
    citation : str
        Source or derivation of the bound.
    """

    value: float
    certified: bool
    assumptions: tuple[str, ...]
    citation: str

    def __float__(self) -> float:
        return _float_or_inf(self.value)


def _float_or_inf(value: Any) -> float:
    """Round an exact bound upward to ``float``, or ``math.inf`` if it is too
    large for float64.

    Infinity is a valid, uninformative ceiling; an ``OverflowError`` from
    the conversion would instead abort the computation the bound is
    checked against.
    """
    try:
        rounded = float(value)
    except OverflowError:
        return math.inf
    if rounded < value:
        return math.nextafter(rounded, math.inf)
    return rounded


def _positive_size(n: int) -> int:
    """Use Python integers before exponentiation, even for NumPy dimensions."""
    n = operator.index(n)
    if n < 1:
        raise ValueError(f"n must be a positive integer; got {n!r}")
    return n


##############################################################################
# Counting (pure combinatorics; no measure or version dependence)
##############################################################################


def number_of_possible_distinctions(n: int) -> int:
    """Number of candidate distinctions in a system of n units.

    The ``2**n - 1`` candidates correspond to the nonempty mechanisms.
    """
    return (1 << _positive_size(n)) - 1


def number_of_possible_distinctions_of_order(n: int, k: int) -> int:
    """Number of candidate distinctions with mechanism size k."""
    n = _positive_size(n)
    k = operator.index(k)
    if not 1 <= k <= n:
        raise ValueError(f"order must satisfy 1 <= k <= {n}; got {k}")
    return math.comb(n, k)


def number_of_possible_relations(n: int) -> int:
    """Number of candidate relations in a system of n units.

    Every nonempty subset of the candidate distinctions gives a candidate
    relation (Sec. 2.2). The exact count ``2**(2**n - 1) - 1`` needs
    ``2**n - 1`` bits. Call :func:`number_of_possible_distinctions` to
    obtain that bit length without constructing the count.
    """
    return (1 << number_of_possible_distinctions(n)) - 1


def _f(n: int, j: int) -> int:
    """Size->=2 subsets of the purview slots containing a fixed j-unit set.

    In the unique-purview scenario there are 2**(n - j) purviews
    containing the fixed set, each contributing a cause slot and an
    effect slot: 2**(n - j + 1) slots in total.
    """
    slots = 1 << (n - j + 1)
    return (1 << slots) - 1 - slots


def number_of_possible_relation_faces_with_unique_purviews_of_order(
    n: int, k: int
) -> int:
    """Number of candidate relation faces whose overlap has exactly k units.

    Counts subsets of size at least 2 of the 2(2**n - 1) cause/effect
    purview slots whose purviews intersect in exactly k units, in the
    scenario where every nonempty subset of units appears as exactly one
    cause and one effect purview. Computed by inclusion-exclusion over
    the overlap set.
    """
    n = _positive_size(n)
    k = operator.index(k)
    if not 1 <= k <= n:
        raise ValueError(f"order must satisfy 1 <= k <= {n}; got {k}")
    return math.comb(n, k) * sum(
        (-1) ** i * math.comb(n - k, i) * _f(n, k + i) for i in range(n - k + 1)
    )


def number_of_possible_relation_faces_with_unique_purviews(n: int) -> int:
    """Number of candidate relation faces in the unique-purview scenario."""
    n = _positive_size(n)
    # Inclusion-exclusion over the units shared by the whole face.
    # Count the union directly, without computing all exact overlap orders.
    return sum((-1) ** (j + 1) * math.comb(n, j) * _f(n, j) for j in range(1, n + 1))


##############################################################################
# Domain guard
##############################################################################

# (version, measure) combinations for which the property-test battery in
# test/test_bounds.py confirms the bounds against the real pipeline.
MECHANISM_MEASURE_DOMAIN = frozenset(
    {
        ("IIT_4_0_2023", "GENERALIZED_INTRINSIC_DIFFERENCE"),
        ("IIT_4_0_2026", "GENERALIZED_INTRINSIC_DIFFERENCE"),
    }
)
SYSTEM_MEASURE_DOMAIN = frozenset(
    {
        ("IIT_4_0_2023", "GENERALIZED_INTRINSIC_DIFFERENCE"),
        ("IIT_4_0_2026", "INTRINSIC_INFORMATION"),
    }
)
# The n(n - 1) system bound counts connections severed by set partitions,
# which never cut self-connections; schemes that sever them break it.
SYSTEM_PARTITION_SCHEME_DOMAIN = frozenset({"DIRECTED_SET_PARTITION"})


def _require_valid_domain() -> None:
    """Raise unless the active config is in the confirmed mechanism-level domain."""
    version = config.formalism.iit.version
    measure = config.formalism.iit.mechanism_phi_measure
    if (version, measure) not in MECHANISM_MEASURE_DOMAIN:
        raise ValueError(
            f"the mechanism-level bounds are not confirmed for "
            f"(version={version!r}, mechanism_phi_measure={measure!r}); "
            f"confirmed combinations: {sorted(MECHANISM_MEASURE_DOMAIN)}. "
            f"See {CITATION}"
        )


def _require_valid_system_measure_domain() -> None:
    """Raise unless the active version and system measure are in the
    confirmed system-level domain."""
    version = config.formalism.iit.version
    measure = config.formalism.iit.system_phi_measure
    if (version, measure) not in SYSTEM_MEASURE_DOMAIN:
        raise ValueError(
            f"the system-level bound is not confirmed for "
            f"(version={version!r}, system_phi_measure={measure!r}); "
            f"confirmed combinations: {sorted(SYSTEM_MEASURE_DOMAIN)}. "
            f"See {CITATION}"
        )


def _require_valid_system_domain() -> None:
    """Raise unless the active config is in the confirmed system-level domain."""
    _require_valid_system_measure_domain()
    scheme = config.formalism.iit.system_partition_scheme
    if scheme not in SYSTEM_PARTITION_SCHEME_DOMAIN:
        raise ValueError(
            f"the system-level bound assumes a partition scheme that does "
            f"not sever self-connections; got system partition scheme "
            f"{scheme!r}, confirmed: {sorted(SYSTEM_PARTITION_SCHEME_DOMAIN)}. "
            f"See {CITATION}"
        )


##############################################################################
# Per-object bounds
##############################################################################


_TPM_ASSUMPTION = ("conditionally independent TPM",)


def _core_assumptions(alphabet_sizes: Sequence[int] | None) -> tuple[str, ...]:
    """The assumptions of a per-object bound: binary units unless the
    alphabet sizes are given."""
    if alphabet_sizes is None:
        return _CORE_ASSUMPTIONS
    return ("units with the given alphabet sizes", *_TPM_ASSUMPTION)


def _summed_log2(units: Iterable[int], alphabet_sizes: Sequence[int]) -> float:
    """``Σ log₂ k`` over ``units``, where ``k`` is each unit's alphabet size."""
    return math.fsum(math.log2(int(alphabet_sizes[unit])) for unit in units)


def distinction_phi_upper_bound(
    mechanism: Iterable[int],
    purview: Iterable[int],
    alphabet_sizes: Sequence[int] | None = None,
    direction: Any = None,
) -> UpperBound:
    """Upper bound on φ of a mechanism over a candidate purview.

    Parameters
    ----------
    mechanism, purview : Iterable[int]
        The mechanism and the candidate purview. Over binary units only
        their sizes matter.
    alphabet_sizes : Sequence[int], optional
        The number of states of each unit, indexed by unit index. When
        omitted, every unit is taken to be binary.
    direction : Direction, optional
        With ``alphabet_sizes``, the direction of the distinction. When
        omitted, the larger of the cause and effect bounds is returned,
        which holds for either direction.

    Returns
    -------
    UpperBound
        Over binary units, ``φ(m, Z) ≤ |M||Z|``, the number of potential
        causal connections between the mechanism and the purview
        (Zaeemzadeh & Tononi 2024, Theorem 1). With ``alphabet_sizes``,
        each connection counts log₂ of the number of states of its earlier
        unit: ``|Z| · Σ_{m ∈ M} log₂ k_m`` for effects and
        ``|M| · Σ_{z ∈ Z} log₂ k_z`` for causes, the maximum possible φ over
        the partition that severs every connection.

    Raises
    ------
    ValueError
        If the mechanism or the purview is empty, or the configuration is
        outside the confirmed domain.
    """
    _require_valid_domain()
    mechanism = tuple(mechanism)
    purview = tuple(purview)
    if len(mechanism) < 1 or len(purview) < 1:
        raise ValueError("mechanism and purview must be nonempty")
    if alphabet_sizes is None:
        value: float = len(mechanism) * len(purview)
    else:
        from pyphi.direction import Direction

        effect = len(purview) * _summed_log2(mechanism, alphabet_sizes)
        cause = len(mechanism) * _summed_log2(purview, alphabet_sizes)
        if direction is None:
            value = max(cause, effect)
        else:
            value = cause if direction == Direction.CAUSE else effect
    return UpperBound(
        value=value,
        certified=True,
        assumptions=_core_assumptions(alphabet_sizes),
        citation="Theorem 1",
    )


def partition_phi_upper_bound(
    partition: Any,
    alphabet_sizes: Sequence[int] | None = None,
    direction: Any = None,
) -> UpperBound:
    """Upper bound on φ of a mechanism-purview pair under a given partition.

    Parameters
    ----------
    partition
        Any partition exposing ``num_connections_cut()`` and
        ``max_possible_phi()``
        (e.g. :class:`~pyphi.models.partitions.JointPartition`).
    alphabet_sizes : Sequence[int], optional
        The number of states of each unit, indexed by unit index. When
        omitted, every unit is taken to be binary.
    direction : Direction, optional
        The direction in which the partition is evaluated; required with
        ``alphabet_sizes``.

    Returns
    -------
    UpperBound
        Over binary units, ``φ(m, Z, θ) ≤ N(θ)``, the number of connections
        severed by the partition (Zaeemzadeh & Tononi 2024, Lemma 2), which
        holds for any partitioning, valid or not. With ``alphabet_sizes``,
        the partition's
        :meth:`~pyphi.models.partitions.JointPartition.max_possible_phi`:
        each severed connection counts log₂ of the number of states of its
        earlier unit.
    """
    _require_valid_domain()
    if alphabet_sizes is None:
        value = partition.num_connections_cut()
    else:
        value = partition.max_possible_phi(alphabet_sizes, direction)
    return UpperBound(
        value=value,
        certified=True,
        assumptions=_core_assumptions(alphabet_sizes),
        citation="Lemma 2",
    )


def relation_phi_upper_bound(relata_phis: Iterable[float]) -> UpperBound:
    """Upper bound on phi of a relation, given its relata's distinction phis.

    phi_r(d) <= min over relata of phi_d (Sec 2.2): the relation overlap
    is contained in every relatum's purview union.
    """
    _require_valid_domain()
    phis = tuple(float(phi) for phi in relata_phis)
    if not phis:
        raise ValueError("relata_phis must be nonempty")
    return UpperBound(
        value=min(phis),
        certified=True,
        assumptions=_CORE_ASSUMPTIONS,
        citation="Sec 2.2",
    )


def system_phi_upper_bound(
    n: int, alphabet_sizes: Sequence[int] | None = None
) -> UpperBound:
    """Upper bound on system integrated information for n units.

    Parameters
    ----------
    n : int
        The number of units of the system.
    alphabet_sizes : Sequence[int], optional
        The number of states of each of the system's ``n`` units. When
        omitted, every unit is taken to be binary.

    Returns
    -------
    UpperBound
        For two or more binary units, ``φₛ ≤ n(n − 1)`` (Zaeemzadeh &
        Tononi 2024, Table 2, citing Marshall et al. 2023): φₛ is bounded
        by the number of connections cut by the selected partition, and a
        partition that severs no self-connection cuts at most ``n(n − 1)``
        (all connections between units, at the atomic partition). With
        ``alphabet_sizes`` each of the ``n − 1`` connections leaving a unit
        counts log₂ of its number of states, giving ``(n − 1) · Σ log₂ kᵢ``.

        A single unit has one partition, the total cut, which severs its
        self-connection, so the ceiling is the maximum possible φ over
        that cut: one bit for a binary unit, ``log₂ k`` in general
        (Marshall et al. 2023, Theorem 1).

    Raises
    ------
    ValueError
        If ``n`` is not positive, ``alphabet_sizes`` does not have ``n``
        entries, or the configuration is outside the confirmed domain.

    See Also
    --------
    system_partition_phi_upper_bound :
        The tighter ceiling for a given partition, which also covers
        partitions that sever self-connections.
    intrinsic_information_upper_bound :
        The much smaller ceiling that holds under the intrinsic-information
        requirement (Mayner et al. 2026).
    """
    _require_valid_system_domain()
    n = _positive_size(n)
    if alphabet_sizes is not None and len(alphabet_sizes) != n:
        raise ValueError(
            f"alphabet_sizes must have one entry per unit; got "
            f"{len(alphabet_sizes)} entries for n={n}"
        )
    if n == 1:
        return UpperBound(
            value=(
                1 if alphabet_sizes is None else _summed_log2(range(n), alphabet_sizes)
            ),
            certified=True,
            assumptions=(
                *_core_assumptions(alphabet_sizes),
                "the only partition of a single unit is the total cut",
            ),
            citation="Marshall et al. (2023), Theorem 1",
        )
    return UpperBound(
        value=(
            n * (n - 1)
            if alphabet_sizes is None
            else (n - 1) * _summed_log2(range(n), alphabet_sizes)
        ),
        certified=True,
        assumptions=(
            *_core_assumptions(alphabet_sizes),
            "system partitions do not sever self-connections",
        ),
        citation="Table 2",
    )


def system_partition_phi_upper_bound(
    partition: Any, alphabet_sizes: Sequence[int] | None = None
) -> UpperBound:
    """Upper bound on φₛ over a given system partition.

    Parameters
    ----------
    partition
        A system partition exposing ``max_possible_phi()``
        (e.g. :class:`~pyphi.models.partitions.DirectedSetPartition` or
        :class:`~pyphi.models.partitions.TotalCut`).
    alphabet_sizes : Sequence[int], optional
        The number of states of each unit, indexed by unit index. When
        omitted, every unit is taken to be binary.

    Returns
    -------
    UpperBound
        ``φₛ(s, θ) ≤ Σ log₂ k_a`` over the connections a→b that θ severs,
        where ``k_a`` is the number of states of the source unit: over
        binary units, the number of severed connections (Marshall et al.
        2023, Theorem 1).

    Notes
    -----
    Unlike :func:`system_phi_upper_bound`, this ceiling makes no assumption
    about which connections the partition severs, so it holds for the
    total cut, for edge-cut schemes, and for the single partition of a
    one-unit system. It holds under both IIT 4.0 formalisms, since the
    intrinsic-information requirement can only lower φₛ.

    The proof (Marshall et al. 2023, Appendix B) bounds φₛ by the effect
    side: φₛ ≤ φₑ ≤ log₂ of the ratio of the unpartitioned to the
    partitioned probability of the effect state, which factorizes over
    units. For a unit whose inputs X are severed, the partitioned
    probability is the average of ``|Ω_X|`` non-negative terms, one of
    which is the unpartitioned probability, so the unit's ratio is at most
    ``|Ω_X| = Π_{a ∈ X} k_a``.
    """
    _require_valid_system_measure_domain()
    return UpperBound(
        value=partition.max_possible_phi(alphabet_sizes),
        certified=True,
        assumptions=_core_assumptions(alphabet_sizes),
        citation="Marshall et al. (2023), Theorem 1",
    )


def _first_sia_strategy() -> str | None:
    """Return the first tie-resolution key governing system MIP selection."""
    strategy = config.formalism.iit.sia_tie_resolution
    if isinstance(strategy, str):
        return strategy
    return strategy[0] if strategy else None


def _effect_perturbation_applicable() -> bool:
    """Whether the active configuration satisfies the premises of
    :func:`system_effect_perturbation_upper_bound`.

    The bound holds under IIT 4.0 (2023 or 2026) with the directed set
    partition scheme whenever system MIP selection minimizes normalized φ or
    raw φ first.
    """
    from pyphi.partition import directed_set_partitions
    from pyphi.partition import system_partition_types

    iit = config.formalism.iit
    return (
        (iit.version, iit.system_phi_measure) in SYSTEM_MEASURE_DOMAIN
        and iit.system_partition_scheme == "DIRECTED_SET_PARTITION"
        and system_partition_types.get("DIRECTED_SET_PARTITION")
        is directed_set_partitions
        and _first_sia_strategy() in ("NORMALIZED_PHI", "PHI")
    )


def _effect_perturbation_singleton_variation(
    ftpm: Any, u: int, full_state: tuple[int, ...], *, exact: bool
) -> Fraction | float:
    """Return ``|p(1 | 0) − p(1 | 1)|`` for a binary singleton unit ``u``."""
    zero: Fraction | float = Fraction(0) if exact else 0.0
    if not config.formalism.iit.single_micro_units_with_selfloops_have_phi:
        return zero
    parents = ftpm.parents(u)
    if u not in parents:
        return zero
    axis = parents.index(u)
    idx = [full_state[p] for p in parents]
    table = ftpm.compact_factor(u)
    p0 = float(table[tuple(idx)][1])
    idx[axis] = 1 - idx[axis]
    p1 = float(table[tuple(idx)][1])
    if exact:
        return abs(Fraction.from_float(p0) - Fraction.from_float(p1))
    return abs(p0 - p1)


def _sender_outgoing_variation(
    targets: list[tuple[int, int]],
    tables: list[Any],
    base_indices: list[list[int]],
    base_probs: list[float],
    *,
    exact: bool,
) -> Fraction | float:
    """Return ``Σ_{(j, axis)} |p_j(1 | s) − p_j(1 | s⊕i)|`` for one sender."""
    if exact:
        total = Fraction(0)
        for j, axis in targets:
            idx_j = base_indices[j]
            orig = idx_j[axis]
            idx_j[axis] = 1 - orig
            p_flip = float(tables[j][tuple(idx_j)][1])
            idx_j[axis] = orig
            total += abs(
                Fraction.from_float(base_probs[j]) - Fraction.from_float(p_flip)
            )
        return total
    diffs: list[float] = []
    for j, axis in targets:
        idx_j = base_indices[j]
        orig = idx_j[axis]
        idx_j[axis] = 1 - orig
        p_flip = float(tables[j][tuple(idx_j)][1])
        idx_j[axis] = orig
        diffs.append(abs(base_probs[j] - p_flip))
    return math.fsum(diffs)


def _effect_perturbation_min_sender_sum(
    system: Any, *, exact: bool
) -> Fraction | float | None:
    """Return the smallest single-sender effect-probability variation in ``system``.

    For a binary unpartitioned system of ``m >= 2`` units in current state ``s``,
    returns ``min_i Σ_{j ≠ i} |p_j(1 | s) − p_j(1 | s⊕i)|`` over the effective
    effect TPM (background fixed to its current state). For ``m == 1``, returns
    ``|p(1 | 0) − p(1 | 1)|`` (or ``0`` when single-unit self-loops carry no
    φ). Returns ``None`` if ``system`` is cut, empty, or non-binary.
    """
    units = tuple(system.unit_indices)
    m = len(units)
    if getattr(system, "is_cut", False) or m == 0:
        return None
    ftpm = system.substrate.factored_tpm
    sizes = ftpm.alphabet_sizes
    if any(int(sizes[u]) != 2 for u in units):
        return None
    full_state = tuple(int(v) for v in system.state)
    if m == 1:
        if len(getattr(system, "partition_indices", units)) != 1:
            return None
        return _effect_perturbation_singleton_variation(
            ftpm, units[0], full_state, exact=exact
        )

    unit_pos = {u: pos for pos, u in enumerate(units)}
    tables: list[Any] = []
    base_indices: list[list[int]] = []
    base_probs: list[float] = []
    outgoing: list[list[tuple[int, int]]] = [[] for _ in range(m)]
    for j, u_j in enumerate(units):
        parents_j = ftpm.parents(u_j)
        table_j = ftpm.compact_factor(u_j)
        idx_j = [full_state[p] for p in parents_j]
        tables.append(table_j)
        base_indices.append(idx_j)
        base_probs.append(float(table_j[tuple(idx_j)][1]))
        for axis, parent in enumerate(parents_j):
            if parent != u_j and parent in unit_pos:
                outgoing[unit_pos[parent]].append((j, axis))

    # A unit with no outgoing parents inside the system certifies zero variation.
    zero: Fraction | float = Fraction(0) if exact else 0.0
    if any(not targets for targets in outgoing):
        return zero

    best: Fraction | float | None = None
    for targets in outgoing:
        total = _sender_outgoing_variation(
            targets, tables, base_indices, base_probs, exact=exact
        )
        if best is None or total < best:
            best = total
            if best == 0:
                break
    return best


def system_effect_perturbation_upper_bound(system: Any) -> UpperBound:
    """Certified upper bound on φₛ from single-sender effect perturbations.

    Evaluates only the current row and the ``m`` single-bit-flipped rows of the
    system's effective effect TPM — without building repertoires, computing
    specified states, or sweeping partitions — to certify an upper bound on φₛ
    that holds uniformly over all specified states under both IIT 4.0 (2023)
    and IIT 4.0 (2026).

    Parameters
    ----------
    system : pyphi.system.System
        An unpartitioned binary system (including :class:`~pyphi.macro.MacroSystem`).

    Returns
    -------
    UpperBound
        For ``m >= 2`` binary units under normalized MIP selection,

        .. math::
            \\varphi_s \\le \\frac{K_{\\max}}{m - 1}
            \\min_{i \\in S} \\sum_{j \\in S \\setminus \\{i\\}}
            \\bigl|p_j(1 \\mid s) - p_j(1 \\mid s^{\\oplus i})\\bigr|,

        where :math:`K_{\\max} = m(m - 1)` (giving prefactor :math:`m`) when
        self-connections are not severed, or :math:`m^2` when
        ``system_partition_include_total`` is enabled. Under raw-φ minimization
        (``sia_tie_resolution`` starting with ``"PHI"``) or for ``m == 1``, the
        prefactor is ``1``.

    Raises
    ------
    ValueError
        If the active configuration is outside the confirmed domain, if
        ``system`` is partitioned, empty, or non-binary, or if
        ``sia_tie_resolution`` does not minimize normalized or raw φ first.

    Notes
    -----
    For each sender ``i``, severing only the ``m − 1`` outgoing connections from
    ``i`` to ``S \\ {i}`` is a legal two-part directed set partition. On the
    effect side, each receiver ``j ≠ i`` averages its intact probability
    ``a = p_j(s'_j | s)`` with the single-bit-flipped probability
    ``b = p_j(s'_j | s⊕i)``. By convexity of ``1 − log₂(1 + x)`` on ``[0, 1]``,
    ``a · [log₂(2a / (a + b))]⁺ ≤ |a − b| = |p_j(1 | s) − p_j(1 | s⊕i)|``,
    which does not depend on the specified effect state ``s'``. Dividing by
    ``m − 1`` bounds the minimum normalized φ, and multiplying by ``K_max``
    bounds the raw φ after largest-raw tie refinement. The bound is computed in
    exact rational arithmetic over the stored probabilities and rounded upward
    when not integral.
    """
    _require_valid_system_domain()
    strategy0 = _first_sia_strategy()
    if strategy0 not in ("NORMALIZED_PHI", "PHI"):
        raise ValueError(
            "system_effect_perturbation_upper_bound requires sia_tie_resolution "
            f"to minimize NORMALIZED_PHI or PHI first; got {strategy0!r}"
        )
    if getattr(system, "is_cut", False):
        raise ValueError(
            "system_effect_perturbation_upper_bound requires an unpartitioned system"
        )
    min_sum = _effect_perturbation_min_sender_sum(system, exact=True)
    if min_sum is None:
        raise ValueError(
            "system_effect_perturbation_upper_bound requires a nonempty binary system"
        )
    assert isinstance(min_sum, Fraction)
    m = len(system.unit_indices)
    include_total = bool(config.formalism.iit.system_partition_include_total)
    if m == 1 or strategy0 == "PHI":
        exact_bound = min_sum
    else:
        k_max = m * m if include_total else m * (m - 1)
        exact_bound = Fraction(k_max, m - 1) * min_sum
    value: float | int = (
        int(exact_bound) if exact_bound.denominator == 1 else _float_or_inf(exact_bound)
    )
    assumptions = [*_CORE_ASSUMPTIONS]
    if m >= 2 and strategy0 == "NORMALIZED_PHI" and not include_total:
        assumptions.append("system partitions do not sever self-connections")
    return UpperBound(
        value=value,
        certified=True,
        assumptions=tuple(assumptions),
        citation="single-sender effect-perturbation chord bound",
    )


def _effect_perturbation_gating_ceiling(system: Any) -> float | None:
    """Fast certified gating ceiling on PyPhi's tolerance-selected ``sia().phi``.

    Returns ``None`` if the bound does not apply to the active configuration or
    ``system``. For ``m >= 2`` adds the exact tie-refinement slack from
    ``config.numerics.precision`` so that any partition tying the normalized
    minimum within ``numerics.eq`` remains at or below the returned ceiling.
    """
    if not _effect_perturbation_applicable():
        return None
    tol = 10.0 ** (-int(config.numerics.precision))
    if tol >= 0.5:
        return None
    min_sum = _effect_perturbation_min_sender_sum(system, exact=False)
    if min_sum is None:
        return None
    assert isinstance(min_sum, float)
    m = len(system.unit_indices)
    if m == 1:
        return math.nextafter(min_sum, math.inf) if min_sum > 0.0 else 0.0
    strategy0 = _first_sia_strategy()
    if strategy0 == "PHI":
        raw_up = min_sum * (1.0 + 1e-14)
        return max(raw_up + tol, raw_up / (1.0 - tol))
    include_total = bool(config.formalism.iit.system_partition_include_total)
    k_max = m * m if include_total else m * (m - 1)
    raw = (k_max / (m - 1)) * min_sum
    raw_up = raw * (1.0 + 1e-14)
    return max(raw_up + k_max * tol, raw_up / (1.0 - tol))


def _solve_intrinsic_information_ceiling(total_bits: float) -> float:
    """Return g ≥ 0 with ``g · (2**g + 1) = total_bits``, rounded upward.

    Parameters
    ----------
    total_bits : float
        ``N = log₂|Ω_S|``, non-negative.

    Returns
    -------
    float
        The root, which is unique because ``g · (2**g + 1)`` increases
        strictly from 0 on ``g ≥ 0``. The returned float is not below the
        exact root.

    Notes
    -----
    The root is at most ``N/2``. Also, if ``N = m * 2**e`` with
    ``0.5 <= m < 1``, then at ``g = max(1, e)`` the left-hand side
    exceeds ``N``. Use the smaller upper endpoint so the interior
    powers of two stay representable even when ``N >= 4096``.
    Bisect until the endpoints are adjacent floats. Evaluating the
    left-hand side in floating point has a relative error of a few units
    in the last place, and the root is no more sensitive than that, so the
    upper end is raised by four units in the last place to keep the result
    a ceiling.
    """
    if total_bits <= 0:
        return 0.0
    lower = 0.0
    upper = min(total_bits / 2, max(1, math.frexp(total_bits)[1]))
    while True:
        middle = lower + (upper - lower) / 2
        if middle <= lower or middle >= upper:
            break
        if middle * (2.0**middle + 1.0) < total_bits:
            lower = middle
        else:
            upper = middle
    return upper * (1.0 + 4.0 * sys.float_info.epsilon)


def intrinsic_information_upper_bound(
    n: int | None = None, alphabet_sizes: Sequence[int] | None = None
) -> UpperBound:
    """Upper bound on the intrinsic information ii(s) of a system, and so
    on φₛ under the intrinsic-information requirement.

    Exactly one of ``n`` and ``alphabet_sizes`` must be given.

    Parameters
    ----------
    n : int, optional
        The number of units of the system, all binary.
    alphabet_sizes : Sequence[int], optional
        The number of states of each of the system's units.

    Returns
    -------
    UpperBound
        ``ii(s) ≤ g(N)``, where ``N = log₂|Ω_S| = Σ log₂ kᵢ`` (``n`` for
        binary units) and ``g(N)`` is the solution of ``N = g · (2**g + 1)``.
        Because ``φₛ = min{φ_c, φ_e, ii(s)}`` (Mayner et al. 2026, Eq. 23),
        the same value bounds φₛ under the ``IIT_4_0_2026`` formalism.

    Raises
    ------
    ValueError
        If neither or both arguments are given, or ``n`` is not positive.

    Notes
    -----
    Let s′ be the specified cause state and π = p←_c(s′ | s) its
    probability given the current state (Mayner et al. 2026, Eq. 11). The
    intrinsic cause differentiation is −log₂ π (Eq. 6). The intrinsic
    cause specification is π · log₂(p_c(s | s′) / p_c(s)) (Eq. 9), and by
    Eqs. 10 and 11 the ratio p_c(s | s′) / p_c(s) equals ``|Ω_S| · π``, so
    the specification is π · (N + log₂ π). The intrinsic information is
    the minimum of specification and differentiation over both directions
    (Eq. 13), hence ``ii(s) ≤ min(π · (N + log₂ π), −log₂ π)``.

    Where the first term is positive it increases with π, and the second
    decreases, so the right-hand side is largest where they are equal:
    with ``π = 2**(−g)``, ``2**(−g) · (N − g) = g``, that is
    ``N = g · (2**g + 1)``.

    The ceiling grows like log₂ N: ``g(N) < log₂ N`` for ``N ≥ 2``, because
    ``log₂ N · (N + 1) > N`` there. Values: g(1) ≈ 0.4266, g(2) ≈ 0.7468,
    g(3) = 1, g(4) ≈ 1.208, g(6) ≈ 1.537, g(10) = 2, against 1, 2, 6, 12,
    30 and 90 for :func:`system_phi_upper_bound`.

    The limit is sharp for every positive binary size n. Fix the current
    state and its bitwise complement, and invert every other state. Retain
    each output bit independently with probability ``a = 2**(-g/n)`` and
    flip it otherwise. This noisy permutation preserves the uniform
    distribution. In both directions the current state has the highest
    probability ``a**n = 2**(-g)``, so specification and differentiation
    both equal g.

    For n ≥ 2, losing b other inputs leaves each output correct with
    probability ``q(b) = 1 − a + (2a − 1) 2**(-b)``. The loss
    ``log₂(a/q(b))`` is concave in b and vanishes at zero, so the loss
    per cut link is least at b = n − 1. Cutting all cross-connections
    therefore minimizes normalized loss among directed set partitions
    and maximizes raw loss on ties. Since q(n − 1) ≤ 1/2, the raw score
    is at least ``a**n (n − g) = g``. Thus the 2026 scalar φₛ can attain
    g before specificity and exclusion (``IIT4.PyPhiAudit.sharp``).
    This does not establish that the system is a complex.

    The argument uses the cause side only, so it requires that the cause
    direction be part of ii(s); an analysis restricted to effects is not
    covered. It makes no use of the partition, and it holds for a proper
    subset of a substrate with ``N`` taken over the subset's units, since
    Eqs. 10 and 11 average over the states of the system only. It holds
    for each specification measure the formalism accepts: under
    ``"INTRINSIC_INFORMATION"`` the specified state maximizes the minimum
    of the two terms above, which the same ceiling bounds.
    """
    if (n is None) == (alphabet_sizes is None):
        raise ValueError("provide exactly one of n or alphabet_sizes")
    if alphabet_sizes is None:
        assert n is not None
        n = _positive_size(n)
        total_bits = float(n)
    else:
        total_bits = _summed_log2(range(len(alphabet_sizes)), alphabet_sizes)
    return UpperBound(
        value=_solve_intrinsic_information_ceiling(total_bits),
        certified=True,
        assumptions=(
            "ii(s) includes the cause direction (Mayner et al. 2026, Eq. 13)",
            "cause repertoire by Bayes' rule over the system's states "
            "(Mayner et al. 2026, Eqs. 10-11)",
        ),
        citation="Mayner et al. (2026), Eqs. 6, 9-11, 13",
    )


##############################################################################
# Sum of distinction phi
##############################################################################

_CONSTRUCTION_NOTE = (
    "High-selectivity construction evaluated order by order. Its raw "
    "integration need not be maximal. Binary systems can exceed this profile."
)


def _log2_pi(n: int, k: int, a: int) -> float:
    """log2 of the partitioned single-unit effect probability pi(a).

    In the size-n, order-k high-selectivity construction, when the
    mechanism part connected to a purview unit has size a and contains
    that unit (S3 Appendix, Sec 3).
    """
    trials = n - a
    need = k - a
    if 2 * need <= trials + 1:
        # The omitted lower tail is at most half. Subtracting almost
        # equal logarithms can turn the loss into an apparent zero.
        omitted = sum(math.comb(trials, b) for b in range(need))
        return math.log1p(-omitted / (1 << trials)) / math.log(2)
    numerator = sum(math.comb(trials, b) for b in range(need, trials + 1))
    return math.log2(numerator) - trials


def _log2_pi_bar(n: int, k: int, a: int) -> float:
    """log2 of pi-bar(a): as :func:`_log2_pi`, but the connected part does
    not contain the purview unit. Covers a = 0 (fully severed unit)."""
    # The noised self input must be OFF. It supplies one of the k OFF bits.
    return _log2_pi(n - 1, k - 1, a) - 1.0


def _phi_e_star(n: int, k: int) -> float:
    """Integrated effect information of a size-k mechanism over itself in
    the high-selectivity construction (S3 Appendix, Sec 3).

    Selectivity is 1, so phi at a partition equals the informativeness
    lost. The MIP is among k // 2 + 1 candidates: the bipartitions that
    keep self-connections intact, and the cut severing one mechanism unit
    from all purview units (the only candidate for k = 1). Candidates are
    compared by value normalized by the number of connections severed;
    the returned phi is unnormalized. For k = n every normalized score
    is one. The complete partition attains the largest raw value, n ** 2.
    """
    if k == n:
        return float(n * n)
    candidates: list[tuple[float, int]] = []
    for j in range(1, k // 2 + 1):
        value = -(j * _log2_pi(n, k, j) + (k - j) * _log2_pi(n, k, k - j))
        candidates.append((value, 2 * j * (k - j)))
    value = -(_log2_pi_bar(n, k, k - 1) + (k - 1) * _log2_pi(n, k, k - 1))
    candidates.append((value, k))
    return min(candidates, key=lambda c: (c[0] / c[1], -c[0]))[0]


def _by_order_available() -> bool:
    """Whether the configured mechanism search minimizes loss per cut link."""
    iit = config.formalism.iit
    strategy = iit.mip_tie_resolution
    first = strategy if isinstance(strategy, str) else next(iter(strategy), None)
    return (
        iit.mechanism_partition_scheme == "JOINT_PARTITION_ALL"
        and iit.distinction_phi_normalization == "NUM_CONNECTIONS_CUT"
        and iit.mip_search == "EXACT"
        and first == "NORMALIZED_PHI"
    )


_ORDER_BOUNDS = ("BY_ORDER", "JOINT")
# A partial sum of the positive series for e gives an upper bound on 1/e.
_INV_E_UPPER = Fraction(1) / sum(Fraction(1, math.factorial(j)) for j in range(25))


def _order_relations(n: int, *, joint: bool) -> Fraction:
    """Sum subset weights exactly, using one denominator for every order."""
    scale = math.lcm(*range(1, n + 1)) if joint else 1 << n
    numerator = 0
    for k in range(1, n + 1):
        free = n - k + 1
        if joint:
            level = n * k * (scale // free)
        else:
            h = free // 2
            level = n * k * math.comb(2 * h, h) << (n - 2 * h)
        # Each old subset has 2**count extensions. The 2**count - 1 new
        # nonempty subsets consisting solely of this order pay its level.
        count = math.comb(n, k)
        numerator = ((numerator + level) << count) - level
    return Fraction(numerator, scale)


def _by_order_bound(
    n: int, bound: str, *, distinctions: bool = True, relations: bool = True
) -> UpperBound:
    """Bound one or both sums using the shared effect table."""
    _require_valid_domain()
    n = _positive_size(n)
    if not _by_order_available():
        raise ValueError(
            f"{bound} requires JOINT_PARTITION_ALL, NUM_CONNECTIONS_CUT, "
            "EXACT search and NORMALIZED_PHI first in mip_tie_resolution"
        )

    joint = bound == "JOINT"
    exact = _order_relations(n, joint=joint) if relations else Fraction()
    if distinctions:
        if joint:
            # Φ has a joint certificate. Only the bound on S needs the extra term.
            exact += n * ((1 << n) - 1)
            if not relations:
                exact += n * ((1 << (n - 1)) - n) * _INV_E_UPPER
        else:
            exact += Fraction(n * n * math.comb(2 * n, n), 1 << n)

    # An integer ceiling can be tighter than rounding to the next float,
    # especially once the relation sum exceeds the binary64 range.
    value: float = math.ceil(exact)
    if exact.denominator != 1:
        value = min(value, _float_or_inf(exact))
    return UpperBound(
        value=value,
        certified=True,
        assumptions=(
            *_CORE_ASSUMPTIONS,
            "one current state and one effect TPM with uniform intervention",
            "at most one distinction per nonempty mechanism",
            "exact minimum of effect loss per severed potential connection",
        ),
        citation=(
            "Joint effect bound (IIT4.PyPhiAudit.Joint.choice_rationalS, "
            "choice_R, choice_Phi)"
            if joint
            else "Bound by mechanism size (IIT4.PyPhiAudit.choice_order_bound)"
        ),
    )


def sum_phi_distinctions_upper_bound(n: int, bound: str = "I") -> UpperBound:
    """Upper bound on the sum of distinction phi for a system of n units.

    Parameters
    ----------
    n : int
        Number of binary units.
    bound : {"I", "II", "III", "BY_ORDER", "JOINT"}, optional
        Which bound to compute.

        ``"I"``
            Eq 6 (certified, not achievable): every mechanism of size
            k at phi = k n; equals (n**2 / 2) 2**n.
        ``"II"``
            Eq 7 (conditional): assumes each purview is assigned to
            exactly one mechanism with matching sizes; equals
            (n (n+1) / 4) 2**n.
        ``"III"``
            Sec 2.1.3 evaluates the high-selectivity reflexive construction
            as a scenario. Its numerical profile is
            sum over K of C(n, K) phi*_e(K).

        ``"BY_ORDER"``
            Certified ceiling ``n² C(2n, n) / 2ⁿ`` for a single structure
            with at most one distinction per mechanism. This improves on
            Bound I for every n ≥ 2.

        ``"JOINT"``
            Certified ceiling ``n (2ⁿ − 1) + n (2**(n−1) − n) / e``.
            It uses the joint effect probability and improves on
            ``BY_ORDER`` for every n ≥ 3.

    Raises
    ------
    ValueError
        If the bound is unknown or the configuration is outside its domain.

    Notes
    -----
    ``BY_ORDER`` and ``JOINT`` bound mathematical scores for one current
    state and effect TPM. Inputs outside each mechanism are independently
    uniform. The effect partition must minimize loss per severed potential link,
    including cuts that disconnect a single input from all targets.
    Any refinement of exact ties is valid. The certificate does not bound
    errors from floating-point evaluation or approximate ties.

    For a mechanism of size k, its distinction φ is at most its effect φ.
    The normalized minimum implies that the latter is at most k times
    each single-input loss, hence at most their sum. Cutting one input
    changes each output probability p to q ≥ p/2. Convexity gives
    ``p max(0, log₂(p/q)) ≤ 2 |p − q|``. For a product of output
    probabilities, expand the logarithm and drop negative terms.

    Fix the remaining k − 1 inputs. For each output probability f, the
    changes from conditioning one of the s = n − k + 1 free inputs are
    correlations E[f Xᵢ] with independent fair signs Xᵢ. Choosing their
    signs to match the correlations bounds twice the sum of absolute
    changes by E|T| for the sum T of s fair signs, since 0 ≤ f ≤ 1.
    This expectation is ``s C(2h, h) / 4**h``, with h = floor(s/2).
    Summing over outputs and retained inputs gives a bound on the mean
    φ of order k of ``n k C(2h, h) / 4**h``, counting missing mechanisms
    as zero. Sum over orders to obtain the ``BY_ORDER`` ceiling.

    ``JOINT`` retains the intact product probability P in every loss.
    At each order this bounds the mean by ``n k / s + k / e``, using
    ``−P ln P ≤ 1/e``. Take the smaller of the two means. For s = 1, 2
    the walk gives ``n k / s``. For s ≥ 3 its expected distance is at
    least 3/2, greater than ``1 + s / (n e)``. Thus only the last two
    orders omit the extra term.

    For an outward rounding of the distinction sum, ``JOINT`` replaces
    ``1/e`` by the reciprocal of the degree-24 Taylor sum for e.
    The coefficient increases by less than ``10**−26``. At large n
    the integer ceiling can therefore exceed the ceiling of the
    real-valued formula.
    """
    if bound in _ORDER_BOUNDS:
        return _by_order_bound(n, bound, relations=False)
    _require_valid_domain()
    n = _positive_size(n)
    if bound == "I":
        return UpperBound(
            value=n * n * (1 << (n - 1)),
            certified=True,
            assumptions=_CORE_ASSUMPTIONS,
            citation="Eq 6",
        )
    if bound == "II":
        return UpperBound(
            value=sum(k * k * math.comb(n, k) for k in range(1, n + 1)),
            certified=False,
            assumptions=(
                *_CORE_ASSUMPTIONS,
                "unique purviews: each purview assigned to exactly one mechanism",
            ),
            citation="Eq 7",
        )
    if bound == "III":
        return UpperBound(
            value=sum(math.comb(n, k) * _phi_e_star(n, k) for k in range(1, n + 1)),
            certified=False,
            assumptions=(*_CORE_ASSUMPTIONS, _CONSTRUCTION_NOTE),
            citation="Sec 2.1.3",
        )
    raise ValueError(
        f"unknown bound id {bound!r}, expected 'I', 'II', 'III', 'BY_ORDER' or 'JOINT'"
    )


##############################################################################
# Sum of relation phi
##############################################################################


def _grouped_subset_min_sum(groups: list[tuple[float, int]]) -> float:
    """Sum, over all subsets of size >= 2 of a multiset of ratios, of the
    subset's minimum (the inner sum of Eq 11).

    The i-th smallest of R elements (1-based) is the minimum of
    2**(R - i) - 1 subsets. Equal-ratio groups are summed as geometric
    series: a group of multiplicity m with ``after`` elements above it
    has total weight 2**after (2**m - 1) - m. The computation is exact
    (arbitrary-precision int) when the ratios are ints. With float ratios
    the result is ``math.inf`` once a term exceeds the float64 range.

    Parameters
    ----------
    groups : list[tuple[float, int]]
        ``(ratio, multiplicity)`` pairs; order irrelevant.
    """
    groups = sorted(groups)
    total_count = sum(multiplicity for _, multiplicity in groups)
    result = 0
    position = 0  # number of elements strictly below the current group
    for ratio, multiplicity in groups:
        after = total_count - position - multiplicity
        weight = (((1 << multiplicity) - 1) << after) - multiplicity
        try:
            result += ratio * weight
        except OverflowError:
            # A float ratio times a weight beyond the float64 range: the
            # ratios are non-negative, so the sum is +inf, a valid ceiling.
            return math.inf
        position += multiplicity
    return result


def _relation_profile(
    n: int, bound: str
) -> tuple[list[tuple[float, int]], float, tuple[str, ...]]:
    """Per-unit (ratio, multiplicity) groups, self-relation term, and
    extra assumptions for a sum-of-relation-phi scenario.

    The profiles realize the corresponding sum-of-distinction-phi
    scenarios (Table 3):

    - ``"II"``: every purview is the mechanism itself; a unit relates the
      mechanisms containing it; ratio ``|M|``.
    - ``"III"``: the high-selectivity construction profile as implemented
      in the paper's published experiment code (ratio phi*_K / K over all
      distinctions). The paper text instead assumes cause purviews span
      the system (ratio phi*_K / n); the implemented profile dominates
      both readings.
    """
    groups: list[tuple[float, int]]
    self_term: float
    if bound == "II":
        groups = [(k, math.comb(n - 1, k - 1)) for k in range(1, n + 1)]
        self_term = sum(k * k * math.comb(n, k) for k in range(1, n + 1))
        extra = (
            "unique purviews: each purview assigned to exactly one mechanism",
            "Bound II extremal purview profile (every purview is its mechanism)",
        )
    elif bound == "III":
        phi_star = {k: _phi_e_star(n, k) for k in range(1, n + 1)}
        groups = [(phi_star[k] / k, math.comb(n, k)) for k in range(1, n + 1)]
        self_term = sum(math.comb(n, k) * phi_star[k] for k in range(1, n + 1))
        extra = (
            _CONSTRUCTION_NOTE,
            "Bound III extremal purview profile (high-selectivity construction)",
        )
    else:
        raise ValueError(
            f"unknown bound id {bound!r}, expected 'I', 'II', 'III', 'GENERAL',"
            " 'BY_ORDER' or 'JOINT'"
        )
    return groups, self_term, extra


def sum_phi_relations_upper_bound(n: int, bound: str = "I") -> UpperBound:
    """Upper bound on the sum of relation phi (self-relations included).

    Bound I in Table 3 also bounds any resolved binary structure with
    at most one distinction per mechanism. A distinction over mechanism
    M has φ at most ``n |M|`` by Theorem 1 of Zaeemzadeh and Tononi (2024).
    Each relation contributes at most the smallest φ among its relata
    (Eqs. 8 and 9). Extend the sum to all nonempty sets of mechanisms.
    A set with minimum mechanism order k contributes n at each level
    from one to k. If D is the number of mechanisms at or above a
    level, that level contributes n times ``2**D - 1``.

    For ``bound="BY_ORDER"``, use the assumptions and order means from
    :func:`sum_phi_distinctions_upper_bound`. Group all nonempty subsets
    by their smallest mechanism size k. Each contribution is at most
    the mean φ of its size-k members. By symmetry, each of the C size-k
    mechanisms carries equal weight. With H larger mechanisms this gives
    ``(2**C − 1) 2**H`` times the order mean, including self-relations.

    For ``bound="JOINT"``, use the same assumptions and subset counts,
    with level ``n k / (n − k + 1)`` in place of the order mean.
    Within each order, group mechanisms by whether their cost in
    the joint effect bound is below this level. The greater weight
    of subsets meeting the lower group pays for excess in the upper
    group. The level need not bound each mechanism's φ.

    Bounds I, BY_ORDER and JOINT construct integers with about ``2**n`` bits.
    For large systems, ``bound="GENERAL"`` avoids materializing that
    integer. Bounds II and III assume their respective extremal purview
    profiles from Table 3.

    For ``bound="GENERAL"``: the certified growth bound of Eq 16, built
    from ``S(o) <= n 2**(n-1)`` (Theorem 1) and ``|Z(o)| <= 2**n - 1`` via
    the Eq 14 linear-program maximum, summed over all 2n unit-states, plus
    the Eq 6 ceiling on self-relations.
    """
    if bound in _ORDER_BOUNDS:
        return _by_order_bound(n, bound, distinctions=False)
    _require_valid_domain()
    n = _positive_size(n)
    if bound == "I":
        count = 0
        layers = 0
        for k in range(n, 0, -1):
            count += math.comb(n, k)
            layers += (1 << count) - 1
        return UpperBound(
            value=n * layers,
            certified=True,
            assumptions=(*_CORE_ASSUMPTIONS, "at most one distinction per mechanism"),
            citation="Theorem 1 and Eqs 8-9 (derived ceiling equal to Table 3, I)",
        )
    if bound == "GENERAL":
        # From n >= 11, num_relata = 2**n - 1 >= 2047 so 2**num_relata / num_relata
        # exceeds float64 range (> 10**600); avoid materializing 2**(2**n - 1).
        if n >= 11:
            return UpperBound(
                value=math.inf,
                certified=True,
                assumptions=_CORE_ASSUMPTIONS,
                citation="Eq 16",
            )
        budget = Fraction(n * 2**n, 2)  # S(o) <= n 2**(n-1)
        num_relata = 2**n - 1  # |Z(o)| <= number of distinctions
        per_unit_state = budget * (Fraction(2**num_relata - 1, num_relata) - 1)
        exact = Fraction(n * n * (1 << (n - 1))) + 2 * n * per_unit_state
        value = int(exact) if exact.denominator == 1 else _float_or_inf(exact)
        return UpperBound(
            value=value,
            certified=True,
            assumptions=_CORE_ASSUMPTIONS,
            citation="Eq 16",
        )
    groups, self_term, extra = _relation_profile(n, bound)
    value = self_term + n * _grouped_subset_min_sum(groups)
    return UpperBound(
        value=value,
        certified=False,
        assumptions=(*_CORE_ASSUMPTIONS, *extra),
        citation="Eqs 11-15, Table 3",
    )


def big_phi_upper_bound(n: int, bound: str = "I") -> UpperBound:
    """Upper bound on big phi: the sum of all distinction and relation phi.

    Bounds I and GENERAL hold for resolved structures under the stated
    assumptions. Bounds II and III require their respective profiles.
    ``BY_ORDER`` combines the ceilings from
    :func:`sum_phi_distinctions_upper_bound` and
    :func:`sum_phi_relations_upper_bound` before rounding.
    ``JOINT`` bounds both sums together by its relation ceiling plus
    ``n (2ⁿ − 1)``. Subtracting two ceilings cannot establish a bound
    on the distinction sum alone. Both profiles require exact normalized
    effect minima and construct about ``2**n`` bits.
    """
    if bound in _ORDER_BOUNDS:
        return _by_order_bound(n, bound)
    distinctions = sum_phi_distinctions_upper_bound(
        n, bound="I" if bound == "GENERAL" else bound
    )
    relations = sum_phi_relations_upper_bound(n, bound=bound)
    assumptions = tuple(
        dict.fromkeys((*distinctions.assumptions, *relations.assumptions))
    )
    return UpperBound(
        value=distinctions.value + relations.value,
        certified=distinctions.certified and relations.certified,
        assumptions=assumptions,
        citation=f"{distinctions.citation} + {relations.citation}",
    )


##############################################################################
# Measured certificates (computed from a distinction set, not a size)
##############################################################################

_MEASURED_ASSUMPTIONS = (
    "resolved distinction set (each mechanism at most once)",
    "relations defined by congruent overlap of maximal-state purviews (Eqs 8-9)",
)


def _measured_bounds(distinctions: Iterable[Any]) -> tuple[float, float]:
    """Return the relation and structure ceilings, rounding each upward once."""
    # Express the measured densities in common integer units. This keeps
    # every per-atom addition exact without a Fraction per incidence.
    scale = 1
    rows = []
    for distinction in distinctions:
        union = distinction.purview_union
        phi = float(distinction.phi)
        if math.isinf(phi):
            return math.inf, math.inf
        numerator, denominator = phi.as_integer_ratio()
        # A distinction without a purview contributes only to the sum of φ_d.
        denominator *= len(union) or 1
        scale = math.lcm(scale, denominator)
        shared = len(distinction.purview_intersection) if union else 0
        rows.append((union, shared, numerator, denominator))

    groups: dict[Any, tuple[int, int]] = {}
    sum_d = self_sum = 0
    for union, shared, numerator, denominator in rows:
        density = numerator * (scale // denominator)
        sum_d += (len(union) or 1) * density
        self_sum += shared * density
        for atom in union:
            count, total = groups.get(atom, (0, 0))
            groups[atom] = count + 1, total + density

    # Eq. 14 uses the mean density. Its product with the exact subset
    # count can fit in a float even when the count itself overflows.
    relations = Fraction(self_sum)
    for k, total in groups.values():
        if k > 1 and total:
            weight = combinatorics.num_subsets_larger_than_one_element(k)
            relations += Fraction(total * weight, k)
    return _float_or_inf(relations / scale), _float_or_inf((relations + sum_d) / scale)


def sum_phi_relations_measured_bound(distinctions: Iterable[Any]) -> UpperBound:
    """Certified upper bound on Σφ_r from a measured distinction set.

    Evaluates the per-atom linear-program maximum (Eqs 13-14) on the
    measured profile: each atom o — a unit in a state, drawn from the
    distinctions' purview unions (Eq 10) — receives the total φ density
    S(o) of the distinctions containing it, and contributes at most
    S(o)·(2^k − 1 − k)/k, where k is the number of those distinctions.
    The self-relation sum is carried exactly (Eq 9), a strict tightening
    of Eq 15. Cost is O(D·n) for D distinctions over n units; no
    relations are enumerated.

    Parameters
    ----------
    distinctions : iterable
        The distinctions of a Φ-structure. Must be a resolved set — each
        mechanism at most once; duplicates would contribute their
        densities twice.

    Returns
    -------
    UpperBound
        Certified. Unlike the size-based bounds, this holds with no
        binary-units, TPM-factorization, or measure assumption: the
        theorem is combinatorial over the relation formula and the
        non-negativity of φ, so there is no config domain guard.

    Notes
    -----
    Atoms are state-tagged units, exactly the objects in each
    distinction's ``purview_union``.

    The certificate holds because the true per-atom contribution (the
    inner sum of Eq 11) satisfies the linear program's budget constraint
    (Eq 13) with equality at the measured S(o), so it cannot exceed the
    program's maximum (Eq 14). For a complete distinction set the exact
    Σφ_r is available at the same cost via
    :meth:`pyphi.relations.AnalyticalRelations.sum_phi`; this function's
    value is the auditable certificate, directly comparable to the
    worst-case ceiling of :func:`sum_phi_relations_upper_bound`.

    The bound uses exact arithmetic on the measured φ values. Only the
    final ceiling is rounded up to a float, or to ``inf`` if it exceeds
    float64 range.
    """
    relations, _ = _measured_bounds(distinctions)
    return UpperBound(
        value=relations,
        certified=True,
        assumptions=_MEASURED_ASSUMPTIONS,
        citation="Eqs 9, 14",
    )


def big_phi_measured_bound(distinctions: Iterable[Any]) -> UpperBound:
    """Certified upper bound on Φ from a measured distinction set.

    The exact sum of distinction φ plus the relation certificate of
    :func:`sum_phi_relations_measured_bound`. For a complete distinction
    set this is a certified ceiling on the Φ of the structure.

    Parameters
    ----------
    distinctions : iterable
        The distinctions of a Φ-structure. Must be a resolved set — each
        mechanism at most once.

    Returns
    -------
    UpperBound
        Certified; same assumptions as
        :func:`sum_phi_relations_measured_bound`.
    """
    _, structure = _measured_bounds(distinctions)
    return UpperBound(
        value=structure,
        certified=True,
        assumptions=_MEASURED_ASSUMPTIONS,
        citation="exact Σφ_d + Eqs 9, 14",
    )


##############################################################################
# High-selectivity construction (S3 Appendix, Sec 3)
##############################################################################


def _construction_tpm(n: int, k: int) -> NDArray[np.float64]:
    """State-by-node TPM of the size-n, order-k high-selectivity construction.

    Unit u turns OFF with probability 1 in exactly the states where u is
    OFF and at least k - 1 other units are OFF (S3 Appendix Eqs 18, 20);
    otherwise it turns ON with probability 1. In this TPM every size-k
    mechanism specifies itself (all-OFF) with probability 1. Rows are in
    little-endian state order.
    """
    n = _positive_size(n)
    k = operator.index(k)
    if not 1 <= k <= n:
        raise ValueError(f"order must satisfy 1 <= k <= {n}; got {k}")
    rows = []
    for state in utils.all_states(n):
        row = []
        for unit in range(n):
            zeros_elsewhere = sum(
                1 for other in range(n) if other != unit and state[other] == 0
            )
            specifies_off = state[unit] == 0 and zeros_elsewhere >= k - 1
            row.append(0.0 if specifies_off else 1.0)
        rows.append(row)
    return np.array(rows)


def _candidate_partitions(n: int, k: int):
    """Yield the k // 2 + 1 candidate MIPs for a size-k mechanism over
    itself in the size-n high-selectivity construction (S3 Appendix, Sec 3).

    For k < n use the self-preserving bipartitions with part sizes
    (j, k - j), then the cut severing mechanism unit 0 from all purview
    units. For k = n the complete partition suffices by raw refinement.
    """
    mechanism = tuple(range(k))
    if k == n:
        yield JointPartition(Part(mechanism, ()), Part((), mechanism))
        return
    for j in range(1, k // 2 + 1):
        first = tuple(range(j))
        rest = tuple(range(j, k))
        yield JointPartition(Part(first, first), Part(rest, rest))
    yield JointPartition(Part(tuple(range(1, k)), mechanism), Part((0,), ()))


##############################################################################
# Report
##############################################################################


def report(n: int | None = None, substrate: Substrate | None = None) -> dict[str, Any]:
    """All size-based bounds for a system of n binary units, in one call.

    Exactly one of ``n`` or ``substrate`` must be given. The report
    constructs the exact relation count. At 40 units, representing
    this count alone takes about 128 GiB. The ``BY_ORDER`` and ``JOINT``
    entries are included when the configuration supports exact
    minimization of effect loss per severed connection.

    Parameters
    ----------
    n : int, optional
        Number of binary units. Mutually exclusive with ``substrate``.
    substrate : Substrate, optional
        A substrate whose size is used; its alphabet must be binary.

    Returns
    -------
    dict
        Mapping from flat keys (e.g. ``"sum_phi_distinctions:I"``,
        ``"big_phi:GENERAL"``) to :class:`UpperBound` values, plus the
        ``int``-valued counting entries.

    Raises
    ------
    ValueError
        If neither or both of ``n`` and ``substrate`` are given, or if
        ``substrate`` has any non-binary unit.
    """
    if (n is None) == (substrate is None):
        raise ValueError("provide exactly one of n or substrate")
    if substrate is not None:
        alphabet_sizes = substrate.factored_tpm.alphabet_sizes
        if not all(size == 2 for size in alphabet_sizes):
            raise ValueError(
                f"bounds assume binary units; alphabet sizes are {alphabet_sizes}"
            )
        n = substrate.size
    assert n is not None
    n = _positive_size(n)
    _require_valid_domain()
    _require_valid_system_domain()
    result: dict[str, Any] = {
        "system_phi": system_phi_upper_bound(n),
        "intrinsic_information": intrinsic_information_upper_bound(n),
    }
    bound_ids = ["I", "II", "III"]
    if _by_order_available():
        bound_ids.extend(_ORDER_BOUNDS)
    for bound_id in bound_ids:
        result[f"sum_phi_distinctions:{bound_id}"] = sum_phi_distinctions_upper_bound(
            n, bound=bound_id
        )
        result[f"sum_phi_relations:{bound_id}"] = sum_phi_relations_upper_bound(
            n, bound=bound_id
        )
        result[f"big_phi:{bound_id}"] = big_phi_upper_bound(n, bound=bound_id)
    result["sum_phi_relations:GENERAL"] = sum_phi_relations_upper_bound(
        n, bound="GENERAL"
    )
    result["big_phi:GENERAL"] = big_phi_upper_bound(n, bound="GENERAL")
    result["number_of_possible_distinctions"] = number_of_possible_distinctions(n)
    result["number_of_possible_relations"] = number_of_possible_relations(n)
    result["number_of_possible_relation_faces_with_unique_purviews"] = (
        number_of_possible_relation_faces_with_unique_purviews(n)
    )
    return result


##############################################################################
# Runtime bound-certificate assertions
##############################################################################


class BoundViolationError(AssertionError):
    """A computed phi exceeded its theorem-certified upper bound.

    Within the certified domain the bound holds for every system, so an
    overshoot proves a formalism bug.
    Raised only when ``config.infrastructure.validate_phi_bounds`` is set and
    the system is in the certified domain (IIT 4.0 + GID/II, binary units,
    and — for the system bound — a set-partition scheme). Subclasses
    :class:`AssertionError` so it reads as a violated invariant.
    """

    def __init__(self, label: str, value: float, bound: UpperBound) -> None:
        super().__init__(
            f"{label}: phi={value!r} exceeds the certified upper bound "
            f"{bound.value!r} ({bound.citation}); this is a proof of a "
            f"formalism bug under assumptions {bound.assumptions}."
        )
        self.label = label
        self.value = value
        self.bound = bound

    def __reduce__(self) -> tuple[object, ...]:
        """Return a reducer that keeps the stored message and attributes."""
        return _reduce_exception(self)


def _bounds_apply_to(system: Any) -> bool:
    """True iff ``system`` is in the bounds' certified *substrate* domain: a
    micro substrate of binary units.

    The bound functions verify the version/measure/scheme config but not the
    substrate, so this gate covers the two substrate assumptions they leave
    implicit:

    - **Binary units.** k-ary φ can legitimately exceed the binary ``|M||Z|``
      and ``n(n-1)`` ceilings.
    - **Micro (not macro).** A :class:`~pyphi.macro.system.MacroSystem` is a
      coarse-graining whose φ_s comes from its micro constituents; a single
      macro unit can have φ_s > 0 while the macro-unit count gives
      ``n(n-1) = 0``. The Zaeemzadeh bounds are stated over the micro
      substrate, so macro systems are out of domain.
    """
    try:
        from pyphi.macro.system import MacroSystem

        if isinstance(system, MacroSystem):
            return False
    except ImportError:
        pass
    try:
        sizes = system.substrate.factored_tpm.alphabet_sizes
    except AttributeError:
        return False
    return all(int(size) == 2 for size in sizes)


def check_phi_bound(
    value: float,
    bound: Callable[[], UpperBound],
    *,
    system: Any,
    label: str,
) -> None:
    """Assert a computed ``value`` does not exceed its certified upper bound.

    A no-op unless ``config.infrastructure.validate_phi_bounds`` is set. Then,
    only inside the certified domain — a binary ``system`` and a config in the
    bound's confirmed version/measure/scheme set — raise
    :class:`BoundViolationError` when ``value`` exceeds the certified ceiling
    by more than the active numerical precision. Outside the certified domain
    (IIT 3.0, non-GID, k-ary, degenerate partitions) it returns silently, so
    there are no false positives.

    ``bound`` is a thunk: the domain gate raises ``ValueError`` out of domain,
    so it is evaluated lazily and caught here. A bound too large for
    float64 (the relation sums from ten units on) is an infinite ceiling,
    which no value exceeds, so it never aborts a finished computation.
    """
    if not config.infrastructure.validate_phi_bounds:
        return
    if not _bounds_apply_to(system):
        return
    try:
        certificate = bound()
    except (ValueError, AttributeError):
        # Out of the certified domain, or the bound's structural inputs (e.g.
        # a partition's severed-connection count) are unavailable — no
        # certified ceiling applies, so skip.
        return
    except OverflowError:
        # The ceiling exceeds the float64 range; it cannot be violated.
        return
    if not certificate.certified:
        return
    tolerance = 10.0**-config.numerics.precision
    if float(value) > _float_or_inf(certificate.value) + tolerance:
        raise BoundViolationError(label, float(value), certificate)
