"""Upper bounds on the integrated information of IIT 4.0.

Each function returns an :class:`UpperBound`: the largest value a quantity
can take, whether that is proved, the assumptions it needs, and its source.

- φ of a mechanism over a purview: :func:`distinction_phi_upper_bound`, or
  :func:`partition_phi_upper_bound` for a given partition.
- φ_r of a relation: :func:`relation_phi_upper_bound`.
- φₛ of a system: :func:`system_phi_upper_bound` from its size,
  :func:`system_partition_phi_upper_bound` for a given partition, and
  :func:`system_effect_perturbation_upper_bound` from its transition
  probabilities.
- The intrinsic information ii(s), and so φₛ under the
  intrinsic-information requirement:
  :func:`intrinsic_information_upper_bound`.
- The sums of φ over the distinctions and over the relations of a structure,
  and their total Φ. From the number of units:
  :func:`sum_phi_distinctions_upper_bound`,
  :func:`sum_phi_relations_upper_bound` and :func:`big_phi_upper_bound`.
  From a computed set of distinctions:
  :func:`sum_phi_relations_measured_bound` and
  :func:`big_phi_measured_bound`.

:func:`report` evaluates every bound that depends only on the number of
units.

Notes
-----
Unless its docstring says otherwise, a bound assumes:

- a conditionally independent TPM, that is, a product of unit TPMs;
- φ computed with the generalized intrinsic difference. A bound that depends
  on how φ is computed raises ``ValueError`` when the active configuration is
  not one for which it is confirmed;
- binary units, unless the function takes ``alphabet_sizes`` and they are
  given. Each severed connection then counts log₂ of the number of states of
  its source unit in place of one bit. A function that takes only a number
  of units cannot check that they are binary; :func:`report` checks it when
  given a :class:`~pyphi.substrate.Substrate`.

The two measured bounds need none of these assumptions, and the bound on
ii(s) follows from the definition of ii(s).

Bounds on a sum over relations grow like ``2**(2**n)``. They are exact
Python integers where possible. A bound that is not an integer is rounded
upward to a float, which is ``inf`` (still an upper bound) when the bound is
too large for a float.

References
----------
Zaeemzadeh A, Tononi G. (2024). Upper bounds for integrated information.
PLOS Computational Biology 20(8): e1012323.
https://doi.org/10.1371/journal.pcbi.1012323

Marshall W, Grasso M, Mayner WGP, et al. (2023). System integrated
information. Entropy 25(2): 334. https://doi.org/10.3390/e25020334

Mayner WGP, Marshall W, Tononi G. (2026). Intrinsic cause-effect power: the
tradeoff between differentiation and specification. Entropy 28(4): 410.
https://doi.org/10.3390/e28040410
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
from pyphi import numerics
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
    """An upper bound on an IIT quantity, with the conditions under which it holds.

    ``float(bound)`` rounds the value upward, so the result is still an upper
    bound, and gives ``inf`` for a value too large for a float.

    Attributes
    ----------
    value : float
        The bound. It is an ``int`` when the bound is an integer, however large.
    certified : bool
        Whether the bound is proved for every system that satisfies
        ``assumptions``. A bound that is not certified also relies on a
        scenario or an open conjecture, listed in ``assumptions``. Another
        system can exceed it, so it cannot be used to rule out a candidate.
    assumptions : tuple of str
        The assumptions under which the bound holds.
    citation : str
        The source or derivation of the bound. A theorem, lemma, equation,
        table or section given without authors is in Zaeemzadeh & Tononi (2024).
    """

    value: float
    certified: bool
    assumptions: tuple[str, ...]
    citation: str

    def __float__(self) -> float:
        return _float_or_inf(self.value)


def _float_or_inf(value: Any) -> float:
    """Round an exact bound upward to a ``float``, or to ``math.inf`` if it is
    too large for one.

    Infinity is still an upper bound, although an uninformative one. An
    ``OverflowError`` from the conversion would instead abort the
    computation whose result the bound is checked against.
    """
    try:
        rounded = float(value)
    except OverflowError:
        return math.inf
    if rounded < value:
        return math.nextafter(rounded, math.inf)
    return rounded


def _positive_size(n: int) -> int:
    """Return ``n`` as a Python ``int``, which cannot overflow when used as an
    exponent, or raise ``ValueError`` if it is not positive.
    """
    n = operator.index(n)
    if n < 1:
        raise ValueError(f"n must be a positive integer; got {n!r}")
    return n


##############################################################################
# Counting (pure combinatorics; no measure or version dependence)
##############################################################################


def number_of_possible_distinctions(n: int) -> int:
    """Number of candidate distinctions in a system of ``n`` units, 2ⁿ − 1.

    Each nonempty subset of the units is a candidate mechanism.

    Parameters
    ----------
    n : int
        The number of units.

    Returns
    -------
    int
        The exact count.
    """
    return (1 << _positive_size(n)) - 1


def number_of_possible_distinctions_of_order(n: int, k: int) -> int:
    """Number of candidate distinctions whose mechanism has ``k`` units.

    Parameters
    ----------
    n : int
        The number of units of the system.
    k : int
        The number of units of the mechanism, from 1 to ``n``.

    Returns
    -------
    int
        The exact count, ``n`` choose ``k``.
    """
    n = _positive_size(n)
    k = operator.index(k)
    if not 1 <= k <= n:
        raise ValueError(f"order must satisfy 1 <= k <= {n}; got {k}")
    return math.comb(n, k)


def number_of_possible_relations(n: int) -> int:
    """Number of candidate relations in a system of ``n`` units, 2^(2ⁿ − 1) − 1.

    Each nonempty set of candidate distinctions is a candidate relation
    (Zaeemzadeh & Tononi 2024, Sec. 2.2).

    Parameters
    ----------
    n : int
        The number of units.

    Returns
    -------
    int
        The exact count. It has 2ⁿ − 1 bits, which take 128 GiB at 40 units.
        To get the number of bits without computing the count, call
        :func:`number_of_possible_distinctions`.
    """
    return (1 << number_of_possible_distinctions(n)) - 1


def _f(n: int, j: int) -> int:
    """Number of sets of two or more purviews that all contain ``j`` given units.

    Every nonempty set of the ``n`` units is one cause purview and one effect
    purview, so ``2**(n - j + 1)`` purviews contain the given units.
    """
    slots = 1 << (n - j + 1)
    return (1 << slots) - 1 - slots


def number_of_possible_relation_faces_with_unique_purviews_of_order(
    n: int, k: int
) -> int:
    """Number of candidate relation faces whose overlap has exactly ``k`` units.

    A face is a set of two or more cause and effect purviews that overlap. The
    count is for the scenario in which every nonempty set of units is exactly
    one cause purview and one effect purview.

    Parameters
    ----------
    n : int
        The number of units of the system.
    k : int
        The number of units in the overlap, from 1 to ``n``.

    Returns
    -------
    int
        The exact count, by inclusion-exclusion over the units of the
        overlap.
    """
    n = _positive_size(n)
    k = operator.index(k)
    if not 1 <= k <= n:
        raise ValueError(f"order must satisfy 1 <= k <= {n}; got {k}")
    return math.comb(n, k) * sum(
        (-1) ** i * math.comb(n - k, i) * _f(n, k + i) for i in range(n - k + 1)
    )


def number_of_possible_relation_faces_with_unique_purviews(n: int) -> int:
    """Number of candidate relation faces when each purview occurs once.

    The sum over every overlap size of
    :func:`number_of_possible_relation_faces_with_unique_purviews_of_order`,
    which describes the scenario.

    Parameters
    ----------
    n : int
        The number of units of the system.

    Returns
    -------
    int
        The exact count.
    """
    n = _positive_size(n)
    # Inclusion-exclusion over the units shared by the whole face.
    # Count the union directly, without computing all exact overlap orders.
    return sum((-1) ** (j + 1) * math.comb(n, j) * _f(n, j) for j in range(1, n + 1))


##############################################################################
# Domain guard
##############################################################################

# (version, measure) combinations for which the property-test battery in
# test/integration/test_bounds.py confirms the bounds against the real pipeline.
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
    """Raise ``ValueError`` unless the mechanism-level bounds are confirmed for
    the active version and mechanism measure.
    """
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
    """Raise ``ValueError`` unless the system-level bounds are confirmed for the
    active version and system measure.
    """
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
    """Raise ``ValueError`` unless the system-level bounds are confirmed for the
    active version and system measure, and the active partition scheme never
    severs a self-connection.
    """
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
    """Return the assumptions of a bound that accepts alphabet sizes: binary
    units unless the sizes are given, and a conditionally independent TPM.
    """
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

    Over binary units φ is at most ``|M||Z|``, the number of potential
    connections between the mechanism M and the purview Z (Zaeemzadeh &
    Tononi 2024, Theorem 1). The bound is certified.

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
        With ``alphabet_sizes``, each connection counts log₂ of the number
        of states of its earlier unit: ``|Z| · Σ_{m ∈ M} log₂ k_m`` for
        effects and ``|M| · Σ_{z ∈ Z} log₂ k_z`` for causes. This is the
        maximum possible φ over the partition that severs every connection.

    Raises
    ------
    ValueError
        If the mechanism or the purview is empty, or the configuration is
        outside the confirmed domain.

    Examples
    --------
    >>> from pyphi.formalism.iit4 import bounds
    >>> bounds.distinction_phi_upper_bound(mechanism=(0, 1), purview=(0, 1, 2)).value
    6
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
    """Upper bound on φ of a mechanism over a purview, for a given partition.

    Over binary units φ is at most N(θ), the number of connections that the
    partition θ severs (Zaeemzadeh & Tononi 2024, Lemma 2). This holds for any
    set of severed connections, even one that is not a valid partition. The
    bound is certified.

    Parameters
    ----------
    partition : JointPartition
        The partition, or any object with its ``num_connections_cut()`` and
        ``max_possible_phi()`` methods.
    alphabet_sizes : Sequence[int], optional
        The number of states of each unit, indexed by unit index. When
        omitted, every unit is taken to be binary.
    direction : Direction, optional
        The direction in which the partition is evaluated; required with
        ``alphabet_sizes``.

    Returns
    -------
    UpperBound
        With ``alphabet_sizes``, the partition's
        :meth:`~pyphi.models.partitions.JointPartition.max_possible_phi`, in
        which each severed connection counts log₂ of the number of states of
        its earlier unit.

    Raises
    ------
    ValueError
        If ``direction`` is missing when it is required, or the configuration
        is outside the confirmed domain.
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
    """Upper bound on φ_r of a relation: the smallest φ_d among its distinctions.

    The overlap of a relation is contained in the union of each distinction's
    cause and effect purviews, so φ_r cannot exceed the φ_d of any of them
    (Zaeemzadeh & Tononi 2024, Sec. 2.2). The bound is certified.

    Parameters
    ----------
    relata_phis : Iterable[float]
        φ_d of each distinction that the relation binds.

    Returns
    -------
    UpperBound
        The smallest of ``relata_phis``.

    Raises
    ------
    ValueError
        If ``relata_phis`` is empty, or the configuration is outside the
        confirmed domain.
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
    """Upper bound on φₛ, the system integrated information, from system size.

    For two or more binary units φₛ is at most ``n(n − 1)``, provided that the
    selected partition severs no self-connection. The bound is certified.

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
        For two or more units, the largest number of connections that a
        partition can sever without severing a self-connection: all
        ``n(n − 1)`` connections between units (Zaeemzadeh & Tononi 2024,
        Table 2, citing Marshall et al. 2023). With ``alphabet_sizes``, each
        of the ``n − 1`` connections leaving a unit counts log₂ of its number
        of states, giving ``(n − 1) · Σ log₂ kᵢ``.

        A single unit has one partition, the total cut, which severs its
        self-connection. The bound is then one bit for a binary unit and
        ``log₂ k`` in general (Marshall et al. 2023, Theorem 1).

    Raises
    ------
    ValueError
        If ``n`` is not positive, ``alphabet_sizes`` does not have ``n``
        entries, or the configuration is outside the confirmed domain, which
        requires the ``DIRECTED_SET_PARTITION`` scheme.

    See Also
    --------
    system_partition_phi_upper_bound :
        The tighter bound for a given partition, which also covers partitions
        that sever self-connections.
    intrinsic_information_upper_bound :
        The much smaller bound under the intrinsic-information requirement
        (Mayner et al. 2026).

    Examples
    --------
    >>> from pyphi.formalism.iit4 import bounds
    >>> bounds.system_phi_upper_bound(3).value
    6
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

    Over binary units φₛ is at most the number of connections that the
    partition severs (Marshall et al. 2023, Theorem 1). Unlike
    :func:`system_phi_upper_bound`, this holds whichever connections are
    severed, so it also covers the total cut, edge-cut schemes and the single
    partition of a one-unit system. The bound is certified.

    Parameters
    ----------
    partition : DirectedSetPartition, TotalCut or EdgeCut
        The system partition, or any object with its ``max_possible_phi()``
        method.
    alphabet_sizes : Sequence[int], optional
        The number of states of each unit, indexed by unit index. When
        omitted, every unit is taken to be binary.

    Returns
    -------
    UpperBound
        ``Σ log₂ k_a`` over the severed connections a→b, where ``k_a`` is the
        number of states of the source unit a: one bit per connection over
        binary units.

    Raises
    ------
    ValueError
        If the configuration is outside the confirmed domain.

    Notes
    -----
    The bound holds under both IIT 4.0 formalisms, since the
    intrinsic-information requirement can only lower φₛ.

    The proof (Marshall et al. 2023, Appendix B) uses the effect side: φₛ ≤ φₑ
    ≤ log₂ of the ratio of the unpartitioned to the partitioned probability
    of the effect state, which factorizes over units. For a unit whose inputs
    X are severed, the partitioned probability is the average of ``|Ω_X|``
    non-negative terms, one of which is the unpartitioned probability. The
    unit's ratio is therefore at most ``|Ω_X| = Π_{a ∈ X} k_a``.
    """
    _require_valid_system_measure_domain()
    return UpperBound(
        value=partition.max_possible_phi(alphabet_sizes),
        certified=True,
        assumptions=_core_assumptions(alphabet_sizes),
        citation="Marshall et al. (2023), Theorem 1",
    )


def _first_sia_strategy() -> str | None:
    """Return the quantity that system partitions are compared on first."""
    strategy = config.formalism.iit.sia_tie_resolution
    if isinstance(strategy, str):
        return strategy
    return strategy[0] if strategy else None


def _effect_perturbation_applicable() -> bool:
    """Whether :func:`system_effect_perturbation_upper_bound` holds under the
    active configuration.

    It does under both IIT 4.0 formalisms with directed set partitions, when
    the minimum partition is selected first on normalized φ or on raw φ.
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
    """Return ``|p(1 | 0) − p(1 | 1)|`` for a system of one binary unit ``u``."""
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
    """Return ``Σ_j |p_j(1 | s) − p_j(1 | s⊕i)|`` for one unit i, where s⊕i is
    the current state s with i flipped and j ranges over i's ``targets``.
    """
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
    """Return the smallest total change that flipping one unit makes.

    For ``m >= 2`` binary units in current state s this is
    ``min_i Σ_{j ≠ i} |p_j(1 | s) − p_j(1 | s⊕i)|``, where s⊕i is s with unit
    i flipped and the background is held in its state. For ``m == 1``
    it is ``|p(1 | 0) − p(1 | 1)|``, or 0 when the configuration gives single
    units no φₛ. Returns ``None`` if ``system`` is partitioned, empty or
    non-binary, or if some unit is neither in the system nor in its background.
    """
    units = tuple(system.unit_indices)
    m = len(units)
    ftpm = system.substrate.factored_tpm
    sizes = ftpm.alphabet_sizes
    if (
        m == 0
        or system.is_partitioned
        or sorted((*units, *system.external_indices)) != list(range(len(sizes)))
        or any(int(sizes[u]) != 2 for u in units)
    ):
        return None
    background = system.background_state
    if background is None:
        background = system.state
    full_state = tuple(
        int((system.state if u in units else background)[u]) for u in range(len(sizes))
    )
    if m == 1:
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
    """Upper bound on φₛ from how much flipping one unit changes the others.

    For each unit, flip its state and add up the changes in the other units'
    next-state probabilities. The smallest of these totals, times a factor that
    depends on the number of units, bounds φₛ. This reads one row of the effect
    TPM per unit plus the current row. It needs no specified state and no
    partition search, so it is a cheap way to show that φₛ is small or zero.
    The bound is certified for every specified state, under both IIT 4.0
    formalisms.

    Parameters
    ----------
    system : System
        An unpartitioned system of binary units, which can be a
        :class:`~pyphi.macro.MacroSystem`.

    Returns
    -------
    UpperBound
        For ``m >= 2`` units, when the minimum partition is selected on
        normalized φ,

        .. math::
            \\varphi_s \\le \\frac{K_{\\max}}{m - 1}
            \\min_{i \\in S} \\sum_{j \\in S \\setminus \\{i\\}}
            \\bigl|p_j(1 \\mid s) - p_j(1 \\mid s^{\\oplus i})\\bigr|,

        where :math:`s^{\\oplus i}` is the current state :math:`s` with unit
        :math:`i` flipped. :math:`K_{\\max}` is the largest number of
        connections a partition can sever: :math:`m(m - 1)`, or :math:`m^2`
        with ``system_partition_include_total``.

        The factor in front is 1 when the minimum partition is selected on
        raw φ (``sia_tie_resolution`` starting with ``"PHI"``). For one unit
        the bound is ``|p(1 | 0) − p(1 | 1)|``, or 0 when
        ``single_micro_units_with_selfloops_have_phi`` is false.

    Raises
    ------
    ValueError
        If the configuration is outside the confirmed domain, which requires
        the ``DIRECTED_SET_PARTITION`` scheme; if ``sia_tie_resolution`` does
        not minimize normalized or raw φ first; or if ``system`` is
        partitioned, empty or non-binary, or leaves out units that are not in
        its background.

    Notes
    -----
    Severing only the ``m − 1`` connections from unit i to the other units is
    a valid directed set partition. Each other unit j then averages its intact
    probability ``a = p_j(s'_j | s)`` with ``b = p_j(s'_j | s⊕i)``, where s'
    is the specified effect state. Because ``1 − log₂(1 + x)`` is convex on
    ``[0, 1]``, ``a · [log₂(2a / (a + b))]⁺ ≤ |a − b|``, and for a binary unit
    ``|a − b| = |p_j(1 | s) − p_j(1 | s⊕i)|`` whatever s' is. Dividing by
    ``m − 1`` bounds the minimum normalized φ, and multiplying by ``K_max``
    bounds φₛ at the partition that attains it.

    The sum uses exact rational arithmetic on the stored probabilities and is
    rounded upward. It bounds the exact φₛ, with no allowance for rounding
    errors in a computed one.
    """
    _require_valid_system_domain()
    strategy0 = _first_sia_strategy()
    if strategy0 not in ("NORMALIZED_PHI", "PHI"):
        raise ValueError(
            "system_effect_perturbation_upper_bound requires sia_tie_resolution "
            f"to minimize NORMALIZED_PHI or PHI first; got {strategy0!r}"
        )
    min_sum = _effect_perturbation_min_sender_sum(system, exact=True)
    if min_sum is None:
        raise ValueError(
            "system_effect_perturbation_upper_bound requires an unpartitioned, "
            "nonempty system of binary units, with all other units in its background"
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
    """Upper bound on the φₛ that :func:`~pyphi.formalism.iit4.sia` reports.

    A fast form of :func:`system_effect_perturbation_upper_bound` in floating
    point, used to skip candidate systems. For ``m >= 2`` it adds an allowance
    for partitions that tie the normalized minimum within
    ``config.numerics.precision``, so that a partition selected through such a
    tie is still at or below the bound. Returns ``None`` if the bound does not
    hold for the active configuration or for ``system``.
    """
    if not _effect_perturbation_applicable():
        return None
    tol = numerics.tolerance()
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
    """Return the g ≥ 0 that solves ``g · (2**g + 1) = total_bits``, rounded up.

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
    ``0.5 <= m < 1``, then at ``g = max(1, e)`` the left-hand side exceeds N.
    Starting from the smaller of these two endpoints keeps the powers of two
    within range even when ``N >= 4096``. Bisection stops when the endpoints
    are adjacent floats. Evaluating the left-hand side in floating point has a
    relative error of a few units in the last place, and the root is no more
    sensitive than that, so the upper endpoint is raised by four units in the
    last place to keep the result an upper bound.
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
    """Upper bound on ii(s), the intrinsic information of a system, from its size.

    Under the intrinsic-information requirement φₛ cannot exceed ii(s) (Mayner
    et al. 2026, Eq. 23), so this also bounds φₛ under ``IIT_4_0_2026``. It is
    far smaller than :func:`system_phi_upper_bound`: 1 against 6 for three
    binary units, and 2 against 90 for ten. The bound is certified.

    Give exactly one of ``n`` and ``alphabet_sizes``.

    Parameters
    ----------
    n : int, optional
        The number of units of the system, all binary.
    alphabet_sizes : Sequence[int], optional
        The number of states of each of the system's units.

    Returns
    -------
    UpperBound
        The solution g of ``N = g · (2**g + 1)``, where N is ``log₂|Ω_S|``,
        the log₂ of the number of states of the system: ``n`` for binary
        units and ``Σ log₂ kᵢ`` in general.

    Raises
    ------
    ValueError
        If neither or both arguments are given, or ``n`` is not positive.

    Notes
    -----
    **Assumptions.** The proof uses only the cause side, so the cause
    direction must be part of ii(s): an analysis restricted to effects is not
    covered. It uses no partition. It holds for a proper subset of a
    substrate, with N taken over the subset's units, since Eqs. 10 and 11
    average over the states of the system only. It holds for every
    specification measure the formalism accepts: under
    ``"INTRINSIC_INFORMATION"`` the specified state maximizes the minimum of
    the two terms below, which has the same bound.

    **Proof.** Let s′ be the specified cause state and π = p←_c(s′ | s) its
    probability given the current state (Mayner et al. 2026, Eq. 11). The
    intrinsic cause differentiation is −log₂ π (Eq. 6). The intrinsic cause
    specification is π · log₂(p_c(s | s′) / p_c(s)) (Eq. 9). By Eqs. 10 and 11
    that ratio equals ``|Ω_S| · π``, so the specification is π · (N + log₂ π).
    ii(s) is the minimum of specification and differentiation over both
    directions (Eq. 13), hence ``ii(s) ≤ min(π · (N + log₂ π), −log₂ π)``.
    Where the first term is positive it increases with π, and the second
    decreases, so the minimum is largest where they are equal. Writing
    ``π = 2**(−g)`` gives ``N = g · (2**g + 1)``.

    **Size.** The bound grows like log₂ N, and is below it for ``N ≥ 2``.
    Values: g(1) ≈ 0.4266, g(2) ≈ 0.7468, g(3) = 1, g(4) ≈ 1.208,
    g(6) ≈ 1.537 and g(10) = 2.

    **Sharpness.** For every n some system of n binary units has
    ``ii(s) = g(n)``, and φₛ equal to it before specificity and exclusion are
    applied. Start from the permutation of states that fixes the current state
    and its complement and sends every other state to its complement. Then flip
    each output bit independently with probability ``1 − a``, where
    ``a = 2**(−g/n)``. In both directions the current state is the most likely
    one, with probability ``a**n = 2**(−g)``, so specification and
    differentiation both equal g. For n ≥ 2, a unit's loss is a concave
    function of the number of inputs it loses, so severing every connection
    between units attains the minimum normalized loss over directed set
    partitions. The raw loss there is at least g, so ii(s) sets φₛ. This does
    not establish that the system is a complex.

    Examples
    --------
    >>> from pyphi.formalism.iit4 import bounds
    >>> round(bounds.intrinsic_information_upper_bound(3).value, 6)
    1.0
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
    """log₂ of the probability that a purview unit is OFF after a partition that
    leaves it connected to ``a`` mechanism units, one of which is itself.

    This is π(a) in the high-selectivity construction for ``n`` units and
    mechanisms of ``k`` units (Zaeemzadeh & Tononi 2024, S3 Appendix, Sec. 3).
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
    """log₂ of the probability that a purview unit is OFF after a partition that
    leaves it connected to ``a`` mechanism units, none of which is itself.

    This is π̄(a), the counterpart of :func:`_log2_pi`. At ``a = 0`` every
    connection to the unit is severed.
    """
    # The noised self input must be OFF. It supplies one of the k OFF bits.
    return _log2_pi(n - 1, k - 1, a) - 1.0


def _phi_e_star(n: int, k: int) -> float:
    """Integrated effect information of a mechanism of ``k`` units over itself
    in the high-selectivity construction for ``n`` units.

    See Zaeemzadeh & Tononi (2024), S3 Appendix, Sec. 3. Selectivity is 1, so
    φ over a partition equals the informativeness that is lost. The minimum
    partition is one of ``k // 2 + 1`` candidates: the bipartitions that keep
    self-connections intact, and the cut that severs one mechanism unit from
    every purview unit (the only candidate for k = 1). Candidates are compared
    on φ divided by the number of severed connections; the φ returned is not
    divided. For k = n every normalized score is one, and the partition that
    severs every connection has the largest φ, ``n ** 2``.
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
    """Whether the active configuration finds the exact minimum over mechanism
    partitions of effect loss per severed connection.
    """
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
    """Return the ``BY_ORDER`` or ``JOINT`` bound on the sum over relations.

    Sums over every nonempty set of mechanisms, in exact arithmetic with one
    common denominator for all mechanism sizes.
    """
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
    """Return the ``BY_ORDER`` or ``JOINT`` bound on the sum over distinctions,
    the sum over relations, or both together.
    """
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
    """Upper bound on the sum of φ over the distinctions of ``n`` binary units.

    ``"I"``, the default, ``"BY_ORDER"`` and ``"JOINT"`` are certified. For
    n ≥ 3 each is tighter than the one before. The last two need the exact search
    over mechanism partitions, which is the default configuration. ``"II"`` and
    ``"III"`` are values for scenarios, which other systems can exceed.

    Parameters
    ----------
    n : int
        The number of units, all binary.
    bound : {"I", "II", "III", "BY_ORDER", "JOINT"}, optional
        Which bound to compute.

        ``"I"`` (default)
            Certified. ``(n²/2) 2ⁿ``: every mechanism M attains its own upper
            bound ``|M| n`` (Zaeemzadeh & Tononi 2024, Eq. 6). For n ≥ 2 no
            system attains it.
        ``"II"``
            Not certified. ``(n(n + 1)/4) 2ⁿ``: the largest value when each
            purview belongs to exactly one mechanism (Eq. 7).
        ``"III"``
            Not certified. ``Σₖ C(n, k) φ*(k)``, where φ*(k) is the effect φ
            of a mechanism of k units in a system where every mechanism of
            that size specifies itself with probability 1 (Sec. 2.1.3).
        ``"BY_ORDER"``
            Certified. ``n² C(2n, n) / 2ⁿ``, below ``"I"`` for every n ≥ 2.
        ``"JOINT"``
            Certified. ``n (2ⁿ − 1) + n (2**(n−1) − n) / e``, below
            ``"BY_ORDER"`` for every n ≥ 3.

    Returns
    -------
    UpperBound
        The bound and its assumptions.

    Raises
    ------
    ValueError
        If ``bound`` is unknown, ``n`` is not positive, or the configuration is
        outside the confirmed domain. ``"BY_ORDER"`` and ``"JOINT"`` also
        require the ``JOINT_PARTITION_ALL`` scheme, the
        ``NUM_CONNECTIONS_CUT`` normalization, ``mip_search="EXACT"`` and
        ``NORMALIZED_PHI`` first in ``mip_tie_resolution``.

    Notes
    -----
    **Assumptions of BY_ORDER and JOINT.** There is one current state, one
    effect TPM and at most one distinction per nonempty mechanism. Inputs
    outside a mechanism are independent and uniform. The effect partition
    minimizes the loss per severed potential connection exactly, over a set of
    partitions that includes disconnecting a single input from every target.
    Any rule for exact ties is allowed. These are bounds on exact values: they
    do not cover rounding errors or a partition selected by an approximate tie.

    **Derivation of BY_ORDER.** A distinction's φ is at most its effect φ. For
    a mechanism of size k, the normalized minimum implies that the effect φ is
    at most k times the loss from disconnecting any one input, hence at most
    the sum of these k losses. Disconnecting one input changes each output
    probability p to some q ≥ p/2, and convexity gives
    ``p max(0, log₂(p/q)) ≤ 2 |p − q|``. For a product of output probabilities,
    expand the logarithm and drop the negative terms.

    Now fix the other k − 1 inputs and consider the s = n − k + 1 inputs that
    could be the k-th. The change in an output probability f from knowing input
    i is a correlation E[f Xᵢ] with an independent fair sign Xᵢ. Since
    0 ≤ f ≤ 1, twice the sum of their absolute values is at most E|T|, where T
    is the sum of s fair signs. With h = floor(s/2) this expectation is
    ``s C(2h, h) / 4**h``. Summing over outputs and retained inputs bounds the
    mean φ over the mechanisms of size k by ``n k C(2h, h) / 4**h``, counting a
    mechanism without a distinction as zero. The bound is the sum over sizes.

    **Derivation of JOINT.** Keeping the intact joint probability P in every
    loss, with ``−P ln P ≤ 1/e``, bounds the same mean by ``n k / s + k / e``.
    The smaller of the two means applies at each size. For s = 1 and 2 that is
    ``n k / s``. For s ≥ 3, E|T| is at least 3/2, which exceeds
    ``1 + s / (n e)``, so the new mean is the smaller. The bound on the sum
    over distinctions is computed with a rational number that exceeds 1/e by
    less than ``10**−26``, so it is rounded upward.

    Examples
    --------
    >>> from pyphi.formalism.iit4 import bounds
    >>> for bound in ("I", "BY_ORDER", "JOINT"):
    ...     print(round(float(bounds.sum_phi_distinctions_upper_bound(4, bound)), 2))
    128.0
    70.0
    65.89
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
    """Sum the smallest member over every subset of two or more ratios.

    This is the inner sum of Eq. 11 of Zaeemzadeh & Tononi (2024). The i-th
    smallest of R ratios (counting from 1) is the minimum of ``2**(R − i) − 1``
    subsets. Equal ratios are summed together as a geometric series: a group of
    multiplicity m with ``after`` ratios above it has total weight
    ``2**after (2**m − 1) − m``. The result is exact when the ratios are
    integers. With float ratios it is ``math.inf`` once a term exceeds the
    range of a float.

    Parameters
    ----------
    groups : list[tuple[float, int]]
        ``(ratio, multiplicity)`` pairs, in any order.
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
    """Return what the bound on the sum over relations needs for one scenario.

    The scenarios are those of the bounds on the sum over distinctions
    (Zaeemzadeh & Tononi 2024, Table 3):

    - ``"II"``: the purview of every mechanism is the mechanism itself, so a
      unit relates the mechanisms that contain it. The ratio of φ to purview
      size is ``|M|``.
    - ``"III"``: the high-selectivity construction. The ratio is ``φ*(K) / K``
      over all distinctions, as in the experiment code published with the
      paper. The text of the paper instead assumes that cause purviews span the
      system, which gives ``φ*(K) / n``. The ratio used here is at least as
      large as either.

    Returns
    -------
    tuple
        The ``(ratio, multiplicity)`` groups for one unit, the sum of φ over
        self-relations, and the assumptions of the scenario.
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
    """Upper bound on the sum of φ over the relations of ``n`` binary units.

    The sum includes self-relations. ``"I"``, the default, ``"BY_ORDER"`` and
    ``"JOINT"`` are certified for a structure with at most one distinction per
    mechanism. For n ≥ 3 each is tighter than the one before. The last two need
    the exact search over mechanism partitions, which is the default
    configuration. ``"II"`` and ``"III"`` are values for scenarios, which other
    systems can exceed.

    Parameters
    ----------
    n : int
        The number of units, all binary.
    bound : {"I", "II", "III", "GENERAL", "BY_ORDER", "JOINT"}, optional
        Which bound to compute.

        ``"I"`` (default)
            Certified. Every mechanism M attains ``|M| n``, and every set of
            mechanisms is a relation with the smallest φ_d in the set
            (Zaeemzadeh & Tononi 2024, Table 3).
        ``"II"``
            Not certified. Assumes that every purview is its own mechanism
            (Table 3).
        ``"III"``
            Not certified. Assumes the φ and purviews of bound III on the sum
            over distinctions (Table 3).
        ``"GENERAL"``
            Certified. The growth bound of Eq. 16, which is looser than
            ``"I"`` for n ≥ 2 but needs little memory for any n. From ten
            units on it is ``inf``.
        ``"BY_ORDER"``, ``"JOINT"``
            Certified. The bounds of the same names on the sum over
            distinctions, extended to relations.

    Returns
    -------
    UpperBound
        The bound and its assumptions. Except with ``"GENERAL"``, computing it
        builds an integer of up to about ``2**n`` bits.

    Raises
    ------
    ValueError
        As for :func:`sum_phi_distinctions_upper_bound`.

    Notes
    -----
    **Bound I.** A distinction over a mechanism M has φ at most ``n |M|``
    (Theorem 1), and a relation has at most the smallest φ among its
    distinctions (Eqs. 8 and 9). Extend the sum to all nonempty sets of
    mechanisms. A set whose smallest mechanism has k units contributes n at
    each level from 1 to k. If D mechanisms have at least a given number of
    units, that level contributes ``n (2**D − 1)``.

    **GENERAL.** For each of the 2n pairs o of a unit and a state, Eq. 14
    bounds the contribution of the relations over o. It uses the number of
    distinctions whose purviews include o, ``|Z(o)| ≤ 2**n − 1``, and the sum
    of their φ per purview unit, ``S(o) ≤ n 2**(n−1)`` (from Theorem 1).
    Self-relations add at most the bound of Eq. 6.

    **BY_ORDER.** Under the assumptions of
    :func:`sum_phi_distinctions_upper_bound`, group the nonempty sets of
    mechanisms by the size k of their smallest member. A set contributes at
    most the mean φ of its members of size k, and by symmetry each of the C
    mechanisms of size k carries equal weight. If H mechanisms are larger,
    these sets contribute at most ``(2**C − 1) 2**H`` times the bound on the
    mean φ at size k.

    **JOINT.** The same count applies with the level ``n k / (n − k + 1)`` in
    place of the mean. This level need not bound the φ of each mechanism.
    Within one size, compare the cost of each mechanism in the joint effect
    bound with the level. More sets include a mechanism below the level than
    consist only of mechanisms above it, and this makes up for the excess of
    the latter.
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
    """Upper bound on Φ, the structure integrated information, of ``n`` binary units.

    Φ is the sum of φ over distinctions and relations. ``"I"``, the default,
    ``"GENERAL"``, ``"BY_ORDER"`` and ``"JOINT"`` are certified for a structure
    with at most one distinction per mechanism.

    Parameters
    ----------
    n : int
        The number of units, all binary.
    bound : {"I", "II", "III", "GENERAL", "BY_ORDER", "JOINT"}, optional
        Which bound to compute, as for :func:`sum_phi_relations_upper_bound`.

    Returns
    -------
    UpperBound
        The bound and its assumptions. For ``"I"``, ``"II"``, ``"III"`` and
        ``"BY_ORDER"`` it is the sum of the bounds of that name on
        distinctions and on relations. ``"GENERAL"`` combines ``"I"`` for
        distinctions with ``"GENERAL"`` for relations. ``"JOINT"`` bounds the
        two sums together, by its bound on relations plus ``n (2ⁿ − 1)``. For
        n ≥ 3 that total is less than the sum of the two separate ``"JOINT"``
        bounds, so subtracting a bound on relations from it does not bound the
        sum over distinctions.

    Raises
    ------
    ValueError
        As for :func:`sum_phi_distinctions_upper_bound`.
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
    """Return the measured bounds on the sum over relations and on Φ, each
    rounded upward once.
    """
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
    """Upper bound on the sum of φ over the relations of given distinctions.

    It is computed from the φ and purviews of the distinctions, without
    enumerating relations, and is usually far tighter than
    :func:`sum_phi_relations_upper_bound`, which knows only the number of
    units. The bound is certified for units with any number of states and any
    measure of φ, so the configuration is not checked.

    Parameters
    ----------
    distinctions : Iterable[Distinction]
        The distinctions of a cause-effect structure. They must be resolved,
        with each mechanism at most once: a duplicate would be counted twice.

    Returns
    -------
    UpperBound
        The bound, computed in exact arithmetic and rounded upward to a float,
        or ``inf`` if it is too large for one.

    See Also
    --------
    pyphi.relations.AnalyticalRelations.sum_phi :
        The exact sum for the same distinctions, at about the same cost.

    Notes
    -----
    For each unit in a state o that occurs in a purview, let k be the number
    of distinctions whose purviews include it and S(o) the sum of their φ_d per
    purview unit. The relations that overlap on o contribute at most
    ``S(o) · (2ᵏ − 1 − k) / k`` (Zaeemzadeh & Tononi 2024, Eqs. 13 and 14). The
    proof needs only the definition of φ_r and φ_d ≥ 0. Self-relations are
    summed exactly (Eq. 9), which is tighter than Eq. 15.

    The cost is O(D · n) for D distinctions over n units.
    """
    relations, _ = _measured_bounds(distinctions)
    return UpperBound(
        value=relations,
        certified=True,
        assumptions=_MEASURED_ASSUMPTIONS,
        citation="Eqs 9, 14",
    )


def big_phi_measured_bound(distinctions: Iterable[Any]) -> UpperBound:
    """Upper bound on Φ, the structure integrated information, of given distinctions.

    The sum of φ over the distinctions plus
    :func:`sum_phi_relations_measured_bound`. The bound is certified under the
    same conditions. It bounds the Φ of a structure when ``distinctions`` holds
    all of the structure's distinctions.

    Parameters
    ----------
    distinctions : Iterable[Distinction]
        The distinctions of a cause-effect structure. They must be resolved,
        with each mechanism at most once.

    Returns
    -------
    UpperBound
        The bound, rounded upward to a float.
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
    """Return the state-by-unit TPM of the high-selectivity construction.

    It is defined for ``n`` units and mechanisms of ``k`` units (Zaeemzadeh &
    Tononi 2024, S3 Appendix, Eqs. 18 and 20). A unit turns OFF with
    probability 1 when it and at least k − 1 other units are OFF, and turns ON
    with probability 1 otherwise. Every mechanism of k units then specifies
    itself, all OFF, with probability 1. Rows are in little-endian state order.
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
    """Yield the partitions that can be the minimum partition of a mechanism of
    ``k`` units over itself in the high-selectivity construction.

    See Zaeemzadeh & Tononi (2024), S3 Appendix, Sec. 3. For k < n these are the
    bipartitions into parts of j and k − j units that keep self-connections
    intact, then the cut that severs mechanism unit 0 from every purview unit.
    For k = n every partition has the same normalized φ, and only the partition
    that severs every connection, which has the largest φ, is needed.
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
    """All bounds that depend only on system size, for ``n`` binary units.

    Give exactly one of ``n`` and ``substrate``.

    Parameters
    ----------
    n : int, optional
        The number of units, all binary.
    substrate : Substrate, optional
        A substrate of binary units, whose size is used.

    Returns
    -------
    dict[str, UpperBound or int]
        The bounds, keyed by quantity and bound name: ``"system_phi"``,
        ``"intrinsic_information"``, and entries such as
        ``"sum_phi_distinctions:I"`` and ``"big_phi:GENERAL"``. The
        ``"BY_ORDER"`` and ``"JOINT"`` entries are present when the
        configuration supports them. The keys that start with
        ``"number_of_possible"`` hold exact counts.

    Raises
    ------
    ValueError
        If neither or both arguments are given, ``substrate`` has a non-binary
        unit, or the configuration is outside the confirmed domain.

    Notes
    -----
    The report includes the exact number of candidate relations, which has
    2ⁿ − 1 bits: 128 GiB at 40 units.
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
    """A computed φ exceeded an upper bound that is proved for it.

    This means that PyPhi computed φ incorrectly. It is raised only when
    ``config.infrastructure.validate_phi_bounds`` is set and the bound's
    assumptions hold: an IIT 4.0 formalism with its own measures, binary units
    and, for the size-based bound on φₛ, a partition that severs no
    self-connection.

    Attributes
    ----------
    label : str
        What was being checked.
    value : float
        The computed value.
    bound : UpperBound
        The bound it exceeded.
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
    """Whether ``system`` is a micro system of binary units.

    The bound functions check the configuration but not the substrate, so this
    covers the two assumptions about the substrate that they leave to the
    caller:

    - **Binary units.** φ over units with more states can exceed the binary
      bounds ``|M||Z|`` and ``n(n − 1)``.
    - **Micro units.** The φₛ of a :class:`~pyphi.macro.system.MacroSystem`
      comes from its micro constituents. A single macro unit can have φₛ > 0,
      while its number of macro units gives ``n(n − 1) = 0``. The bounds of
      Zaeemzadeh & Tononi (2024) are stated for micro units.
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
    """Raise :class:`BoundViolationError` if a value exceeds its upper bound.

    Does nothing unless ``config.infrastructure.validate_phi_bounds`` is set.
    It also returns without checking when no certified bound applies: for a
    system with a non-binary unit, a macro system, a configuration outside the
    confirmed domain, or a bound that is not certified.

    Parameters
    ----------
    value : float
        The computed value.
    bound : Callable[[], UpperBound]
        A function of no arguments that returns the bound. It is called only
        if the check runs. A ``ValueError``, ``AttributeError`` or
        ``OverflowError`` from it means that no bound applies.
    system : System
        The system the value was computed for.
    label : str
        What is being checked, for the error message.

    Raises
    ------
    BoundViolationError
        If ``value`` exceeds the bound by more than
        ``10**-config.numerics.precision``.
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
    if float(value) > _float_or_inf(certificate.value) + numerics.tolerance():
        raise BoundViolationError(label, float(value), certificate)
