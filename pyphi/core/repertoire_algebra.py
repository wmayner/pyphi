"""Repertoire calculations on a System.

Each memoized function has a :class:`pyphi.cache.ContentCache`. Systems
with the same content fingerprint share entries. The cache releases them
when the last carrier of that fingerprint is collected and can evict them
earlier under memory pressure. Cached arrays are read-only.
"""

from __future__ import annotations

import contextlib
import functools
import math
import weakref
from collections.abc import Callable
from collections.abc import Iterator
from collections.abc import Mapping
from collections.abc import Sequence
from contextvars import ContextVar
from functools import wraps
from typing import Any
from typing import NamedTuple
from typing import Never
from typing import Protocol
from typing import cast

import numpy as np
from numpy.typing import NDArray

from pyphi import connectivity as _connectivity
from pyphi import distribution as _dist
from pyphi import numerics
from pyphi import utils as _utils
from pyphi import validate as _validate
from pyphi.cache.content import ContentCache
from pyphi.conf import config
from pyphi.core._unit_factors import _UnitFactors
from pyphi.core.tpm import _unit_ops
from pyphi.data_structures import FrozenMap
from pyphi.direction import Direction
from pyphi.distribution import max_entropy_distribution
from pyphi.distribution import repertoire_shape
from pyphi.measures.distribution import generalized_intrinsic_difference
from pyphi.measures.distribution import repertoire_distance as _repertoire_distance
from pyphi.measures.protocols import CompositeMeasure
from pyphi.measures.protocols import DistributionMeasure
from pyphi.measures.protocols import StateAwareMeasure
from pyphi.measures.protocols import StatefulDistributionMeasure
from pyphi.measures.protocols import satisfies_composite_measure
from pyphi.models import Distinction
from pyphi.models import MaximallyIrreducibleCause
from pyphi.models import MaximallyIrreducibleEffect
from pyphi.models import _null_ria
from pyphi.models.state_specification import StateSpecification
from pyphi.substrate import irreducible_purviews
from pyphi.validate import state_index as _state_index

type _Probabilities = NDArray[np.float64]
type _Scaled = tuple[_Probabilities, NDArray[np.int64]]
type _Tail = tuple[_Probabilities, NDArray[np.int64], tuple[int, ...]]


class _CauseInputs(Protocol):
    """The indexed evidence required to form a cause likelihood."""

    @property
    def state(self) -> tuple[int, ...]: ...

    @property
    def _index2unit(self) -> Mapping[int, _UnitFactors]: ...


# One ContentCache per memoized function name.
_kernel_caches: dict[str, ContentCache] = {}

_UNSET: Any = object()


def _background_conditioning(cs: Any) -> str:
    """Return the cause-side background convention in effect for ``cs``.

    The convention the system pins, or the configured one when it pins
    none. Read once per memoized call, since it is part of every cache key.
    """
    pinned = getattr(cs, "background_conditioning", _UNSET)
    if pinned is _UNSET:
        return cs._resolved_background_conditioning()
    if pinned is not None:
        return pinned
    return config.formalism.iit.background_conditioning


_transient: ContextVar[bool] = ContextVar("pyphi_transient_repertoires", default=False)


@contextlib.contextmanager
def transient_repertoires() -> Iterator[None]:
    """Compute repertoires without storing them in the kernel cache.

    Within this scope every memoized kernel function returns its value
    without admitting it, leaving the cache's occupancy unchanged. Reads
    still hit entries admitted outside the scope.

    Notes
    -----
    A sweep that evaluates a repertoire at every state of a mechanism or
    purview reads each of its intermediates exactly once, while the
    intermediates themselves are full repertoires. Admitting them costs
    the product of the state count and the repertoire size — for an
    n-unit system, order 4ⁿ cells to answer 2ⁿ single-use questions — for
    a hit rate of zero within the sweep. A later single-state probe of the
    same repertoire recomputes rather than
    hitting a retained entry, which is one evaluation against the state
    count's worth of retained cells.

    Scoped to the calling thread (and to the current task under asyncio),
    so a worker suppressing admission does not disturb the others.
    """
    token = _transient.set(True)
    try:
        yield
    finally:
        _transient.reset(token)


def _freeze(result: Any) -> Any:
    """Make an ndarray result read-only; other values pass through."""
    if isinstance(result, np.ndarray):
        return _utils.np_immutable(result)
    return result


def _memoize(fn: Callable, *, cache_name: str | None = None) -> Callable:
    """Memoize a function over System instances by content fingerprint.

    Distinct-but-equivalent Systems (re-constructed, or label-distinct) share
    entries via :class:`~pyphi.cache.content.ContentCache`. A fingerprint's
    entries are evicted when its last live carrier is garbage-collected. Once
    resident memory reaches the configured cache ceiling, occupancy is held
    steady by evicting least recently used entries; setting
    ``cache_repertoires`` to false stops caching entirely, in which case
    computed values are returned but not stored, as does the narrower
    :func:`transient_repertoires` scope. Returned arrays are read-only;
    callers that need a mutable copy must copy explicitly.

    Cache keys carry the resolved cause-side background convention, so
    cause-side entries never cross conventions (effect-side entries are
    duplicated per convention, which only costs anything when a process
    actually flips the option).
    """
    name = cache_name or fn.__name__
    cache = ContentCache(f"kernel.{name}")
    _kernel_caches[name] = cache

    @wraps(fn)
    def wrapper(cs: Any, *args: Any) -> Any:
        if not config.infrastructure.cache_repertoires:
            return _freeze(fn(cs, *args))
        fp = cs._fingerprint
        cache.observe(cs, fp)
        key_args = (_background_conditioning(cs), *args)
        return cache.get_or_compute(
            fp,
            key_args,
            lambda: _freeze(fn(cs, *args)),
            store=not _transient.get(),
        )

    return wrapper


def cache_info() -> dict[str, dict[str, int]]:
    """Return per-function cache size."""
    return {name: {"size": c.size} for name, c in _kernel_caches.items()}


def clear_caches(cs: Any | None = None) -> None:
    """Clear cache entries. If ``cs`` given, clear only that instance's entries."""
    if cs is None:
        for c in _kernel_caches.values():
            c.clear()
        return
    fp = cs._fingerprint
    for c in _kernel_caches.values():
        c.evict(fp)


# ---- repertoire computation ----


@_memoize
def _single_unit_cause_repertoire(
    cs: _CauseInputs, mechanism_node_index: int, purview_set: frozenset[int]
) -> _Probabilities:
    """Single-node cause repertoire — building block for full cause
    repertoires.

    Indexes the mechanism node's per-unit cause factor at
    ``mechanism_node.cause_marginal[..., mechanism_node.state]`` to extract
    the slice corresponding to the node's observed state, then
    marginalizes out the node's inputs that are not in the purview.
    The returned array is the unnormalized per-node contribution;
    normalization is applied in :func:`_cause_repertoire_inner` after
    the per-node contributions are multiplied.

    Alphabet-generic: ``mechanism_node.state`` is an integer index into
    the trailing per-node alphabet axis, so the indexing works
    uniformly for any per-node alphabet size.
    """
    mechanism_node = cs._index2unit[mechanism_node_index]
    tpm = mechanism_node.cause_marginal[..., mechanism_node.state]
    # The result is size 1 on every purview node that is not an input to this
    # mechanism node. It is NOT self-contained canonical: it relies on the
    # ``joint = np.ones(repertoire_shape(...))`` allocation in
    # ``_cause_repertoire_inner`` to broadcast those size-1 axes up to the full
    # purview alphabet. Keeping them size 1 (rather than broadcasting here) is
    # deliberate — the product over mechanism nodes stays cheap.
    return _unit_ops.marginalize_out(tpm, mechanism_node.inputs - purview_set)


@_memoize
def _single_unit_effect_repertoire(
    cs: Any,
    condition: FrozenMap,
    purview_node_index: int,
    direction: Direction,
) -> Any:
    """Single-node effect repertoire — building block for full effect
    repertoires.

    Conditions the purview node's per-unit marginal on the mechanism state
    (``condition``), marginalizes out the node's inputs that are not part of
    the mechanism, then reshapes to the canonical purview shape. Unlike
    :func:`_single_unit_cause_repertoire`, the result is self-describingly
    canonical (this purview node at full alphabet, every other axis size 1),
    so it does not rely on the caller's allocation to broadcast.

    ``direction`` selects whether the effect (``EFFECT``) or cause
    (``CAUSE``) per-unit marginal supplies the factor.
    """
    purview_node = cs._index2unit[purview_node_index]
    if direction == Direction.CAUSE:
        tpm = _unit_ops.condition(purview_node.cause_marginal, condition)
    elif direction == Direction.EFFECT:
        tpm = _unit_ops.condition(purview_node.effect_marginal, condition)
    else:
        _validate.direction(direction)
        raise AssertionError("unreachable")
    nonmechanism_inputs = purview_node.inputs - set(condition)
    tpm = _unit_ops.marginalize_out(tpm, nonmechanism_inputs)
    alphabet_sizes = cs.substrate.factored_tpm.alphabet_sizes
    # Unlike the cause builder, the effect builder reshapes to canonical here,
    # so its output is self-describingly canonical (this purview node at full
    # alphabet, every other axis size 1) regardless of the caller's allocation.
    return tpm.reshape(
        repertoire_shape(
            cs.substrate.unit_indices,
            (purview_node_index,),
            alphabet_sizes=alphabet_sizes,
        )
    )


_FLOAT_EPSILON = float(np.finfo(np.float64).eps)
_SMALLEST_NORMAL = float(np.finfo(np.float64).tiny)
"""The smallest positive normal float64; a smaller positive value is
subnormal and has lost some or all of its significant bits."""


def _rescaled_product(
    shape: tuple[int, ...], factors: Sequence[_Probabilities], *, max_exponent: int = 0
) -> _Probabilities:
    """Product of non-negative arrays rescaled by a common power of two.

    The default places the largest positive entry in ``[0.5, 1)``. The
    product can be normalized even when every entry would underflow at
    its original scale. An entirely zero product stays zero.

    Parameters
    ----------
    shape : tuple[int, ...]
        The shape the factors broadcast to.
    factors : list[numpy.ndarray]
        Non-negative arrays that broadcast to ``shape``.
    max_exponent : int, optional
        Binary exponent of the largest rescaled entry. Raising it keeps
        small terms representable when summing before normalization.

    Returns
    -------
    numpy.ndarray
        The product of ``factors`` times ``2**(max_exponent - e)``,
        where ``e`` is the binary exponent of its largest entry.

    Notes
    -----
    Each factor is split into a mantissa in ``[0.5, 1)`` and a binary
    exponent. The mantissas are multiplied, renormalizing after each step,
    and the exponents are added as integers, so the only rounding is that of
    the mantissa products: about half a unit in the last place per factor.
    Summing logarithms instead would lose precision in proportion to the
    size of the logarithm (a relative error near 1e-13 for a product near
    1e-310).
    """
    mantissa = np.ones(shape)
    exponent = np.zeros(shape, dtype=np.int64)
    for factor in factors:
        factor_mantissa, factor_exponent = np.frexp(factor)
        mantissa, carry = np.frexp(mantissa * factor_mantissa)
        exponent = exponent + factor_exponent + carry
    positive = mantissa > 0
    if not positive.any():
        return np.zeros(shape)
    largest = exponent[positive].max()
    return np.ldexp(mantissa, np.where(positive, exponent - largest + max_exponent, 0))


def _probability_product(probabilities: list[float]) -> float:
    """Product of probabilities, never reporting an underflow as zero.

    Parameters
    ----------
    probabilities : list[float]
        Probabilities in ``[0, 1]``.

    Returns
    -------
    float
        Their product. It is zero only when some factor is zero.

    Raises
    ------
    FloatingPointError
        If every factor is positive but the product is below the smallest
        normal float (about 2.2e-308), where it is zero or has lost
        significant bits.

    Notes
    -----
    A product of positive probabilities is positive: the event is possible,
    however improbable. Returned as ``0.0`` it would be indistinguishable
    from an impossible event, and a measure that compares it with another
    probability by their ratio would report no difference where the true
    logarithm of the ratio is finite and can be large.
    """
    # Multiply Python floats in part order. A true zero may follow a tiny
    # partial product even when NumPy raises on underflow.
    product = math.prod(probabilities, start=1.0)
    if product >= _SMALLEST_NORMAL or any(p == 0.0 for p in probabilities):
        return product
    return _raise_forward_underflow(
        f"the product of the positive probabilities {[float(p) for p in probabilities]}"
    )


def _cause_tail(cs: _CauseInputs, unit: int, value: int) -> _Tail | None:
    """Recover a cause likelihood before a marginal rounded to binary64.

    Eq. 4 can have a positive result below the least representable
    probability. A uniform mean over severed or noisy inputs can too.
    Start from the likelihood before each of these averages.
    """
    from pyphi.core.tpm.marginalization import _frexp_from_array
    from pyphi.core.tpm.marginalization import _frexp_sum
    from pyphi.system import System

    if type(cs) is not System:
        return None
    conditioned = _background_conditioning(cs) == "CONDITION_CURRENT_STATE"
    pair = None if conditioned else cs._cause_tails.get((unit, value))
    raw = None
    if pair is not None:
        parents = tuple(
            p for p in cs.substrate.factored_tpm.parents(unit) if p in cs.unit_indices
        )
    elif conditioned:
        source = cs.effect_marginal
        parents = source.parents(unit)
        raw = source.compact_factor(unit)[..., value]
    elif cs.is_partitioned:
        source = cs.proper_cause_marginal
        slot = cs.unit_indices.index(unit)
        parents = tuple(cs.unit_indices[j] for j in source.parents(slot))
        raw = source.compact_factor(slot)[..., value]
    else:
        return None

    keep = tuple(p for p in parents if p in cs.unit_indices and cs.cm[p, unit])
    drop = tuple(ax for ax, p in enumerate(parents) if p not in keep)
    if pair is None:
        if not drop:
            return None
        assert raw is not None
        pair = _frexp_from_array(raw)
    m, e = pair
    if drop:
        divisor = math.prod(m.shape[ax] for ax in drop)
        m, e = _frexp_sum(m, e, drop)
        m, carry = np.frexp(m / divisor)
        e = e + carry
    return m, e, keep


def _safe_cause_normalization(joint: np.ndarray, total: float, n: int) -> bool:
    """Can division by the likelihood sum recover an accurate posterior?

    A sum of at least one only shrinks each cell. Otherwise even a
    representable posterior can come from a subnormal likelihood or
    a positive likelihood rounded to zero during an earlier average.
    """
    if total >= 1.0:
        return True
    if total < _SMALLEST_NORMAL * joint.size:
        return False
    # Budget one least subnormal per average and multiplication (at most
    # n + 1 per receiver). The least subnormal divided by the least normal
    # is machine epsilon. Above this bound a rounded zero cannot hide a
    # normal posterior, so only positive subnormal likelihoods matter.
    check_zeros = total <= _FLOAT_EPSILON * n * (n + 1)
    if joint.size <= 256:
        # A single pass over native floats avoids NumPy reduction overhead
        # on small repertoires. Bound the temporary list to 256 cells.
        for value in joint.ravel().tolist():
            if value < _SMALLEST_NORMAL and (check_zeros or value > 0.0):
                return False
        return True
    smallest = joint.min()
    if smallest == 0.0 and not check_zeros:
        smallest = joint.min(initial=1.0, where=joint > 0)
    return bool(smallest >= _SMALLEST_NORMAL)


def _cause_product(
    cs: _CauseInputs,
    mechanism: tuple[int, ...],
    purview: frozenset[int],
    shape: tuple[int, ...],
    sums: Sequence[_Probabilities],
) -> _Probabilities:
    """Retain the scale of small cause factors through the final product."""
    tails = [_cause_tail(cs, u, cs.state[u]) for u in mechanism]
    if all(tail is None for tail in tails):
        with np.errstate(under="ignore"):
            return _dist.normalize(_rescaled_product(shape, sums))
    m, e = _scaled_cause_likelihoods(shape, purview, sums, tails)
    pos = m > 0.0
    if not pos.any():
        return np.zeros(shape)
    with np.errstate(under="ignore"):
        return _dist.normalize(np.ldexp(m, np.where(pos, e - e[pos].max(), 0)))


def _scaled_cause_likelihoods(
    shape: tuple[int, ...],
    purview: frozenset[int],
    sums: Sequence[_Probabilities],
    tails: Sequence[_Tail | None],
) -> _Scaled:
    """Multiply likelihoods while retaining each state's own binary scale."""
    from pyphi.core.tpm.marginalization import _frexp_from_array
    from pyphi.core.tpm.marginalization import _frexp_mul
    from pyphi.core.tpm.marginalization import _frexp_sum

    m, e = _frexp_from_array(np.ones(shape))
    for tail, cells in zip(tails, sums, strict=True):
        if tail is None:
            fm, fe = _frexp_from_array(cells)
        else:
            tm, te, parents = tail
            drop = tuple(ax for ax, p in enumerate(parents) if p not in purview)
            fm, fe = _frexp_sum(tm, te, drop)
            fm, fe = fm.reshape(cells.shape), fe.reshape(cells.shape)
        m, e = _frexp_mul(m, e, fm, fe)
    return m, e


def _sum_cause_inputs(array: _Probabilities, axes: Sequence[int]) -> _Probabilities:
    """Sum nonnegative entries before normalizing a tiny cause likelihood.

    Averaging can round half the least positive float to zero. The number
    of assignments averaged out for each unit is independent of the
    purview state, so these divisors cancel in the normalized product.
    """
    for axis in axes:
        array = _unit_ops.sum_input(array, axis)
    return array


def _cause_input_sums(
    cs: _CauseInputs, mechanism: tuple[int, ...], purview_set: frozenset[int]
) -> list[_Probabilities]:
    """Unaveraged factors for a normalized cause distribution."""
    sums = []
    for m in mechanism:
        node = cs._index2unit[m]
        values = node.cause_marginal[..., node.state]
        sums.append(_sum_cause_inputs(values, sorted(node.inputs - purview_set)))
    return sums


def _scaled_cause_probability(
    cs: _CauseInputs,
    mechanism: tuple[int, ...],
    purview: tuple[int, ...],
    shape: tuple[int, ...],
    index: tuple[int, ...],
) -> tuple[float, int]:
    """An observed cause probability as a mantissa and binary exponent.

    Unlike a normalized array, a single entry can keep its own scale even
    when it is too small to be represented relative to the modal state.
    """
    from pyphi.core.tpm.marginalization import _frexp_sum_all

    purview_set = frozenset(purview)
    sums = _cause_input_sums(cs, mechanism, purview_set)
    tails = [_cause_tail(cs, u, cs.state[u]) for u in mechanism]
    m, e = _scaled_cause_likelihoods(shape, purview_set, sums, tails)
    if not m[index]:
        return 0.0, 0
    total, exponent = _frexp_sum_all(m, e)
    return float(m[index]) / total, int(e[index]) - exponent


@_memoize
def _cause_repertoire_inner(
    cs: Any, mechanism: tuple[int, ...], purview: tuple[int, ...]
) -> Any:
    """Joint cause repertoire for non-empty mechanism and purview.

    The joint distribution is the (normalized) product of the per-node
    cause repertoires.

    Notes
    -----
    When the per-node likelihoods are so small that their product leaves the
    float range (a current state that is possible but extremely improbable
    under every cause state), the product is rescaled by a power of two
    before it is normalized, so the repertoire is still the correct
    distribution rather than an array of zeros or of subnormal numbers that
    kept only a few significant bits.
    """
    purview_set: frozenset[int] = frozenset(purview)
    alphabet_sizes = cs.substrate.factored_tpm.alphabet_sizes
    if len(alphabet_sizes) > _MAX_REPERTOIRE_SUBSTRATE_SIZE:
        _raise_repertoire_ndim_error(len(alphabet_sizes))
    # Load-bearing: this canonical-shaped allocation establishes the full
    # purview shape, so per-mechanism-node contributions (which are size 1 on
    # purview nodes they do not constrain — see _single_unit_cause_repertoire)
    # broadcast up correctly. Do not replace with a bare product of the
    # per-node contributions.
    shape = repertoire_shape(
        cs.substrate.unit_indices, purview_set, alphabet_sizes=alphabet_sizes
    )
    _validate_array_size(math.prod(shape), "cause repertoire", purview)
    joint = np.ones(shape)
    factors = [_single_unit_cause_repertoire(cs, m, purview_set) for m in mechanism]
    joint *= functools.reduce(np.multiply, factors)
    total = joint.sum()
    if _safe_cause_normalization(joint, total, len(alphabet_sizes)):
        return joint / total
    # The likelihoods are too small for their product to be represented, or
    # the current state has no possible cause. The repertoire is the
    # normalized product, so it can be formed from a rescaled product; with
    # no possible cause that is the array of zeros, returned as it is.
    sums = _cause_input_sums(cs, mechanism, purview_set)
    return _cause_product(cs, mechanism, purview_set, joint.shape, sums)


@_memoize
def _effect_repertoire_inner(
    cs: Any,
    condition: FrozenMap,
    purview: tuple[int, ...],
    direction: Direction,
) -> Any:
    alphabet_sizes = cs.substrate.factored_tpm.alphabet_sizes
    if len(alphabet_sizes) > _MAX_REPERTOIRE_SUBSTRATE_SIZE:
        _raise_repertoire_ndim_error(len(alphabet_sizes))
    shape = repertoire_shape(
        cs.substrate.unit_indices, purview, alphabet_sizes=alphabet_sizes
    )
    _validate_array_size(math.prod(shape), "effect repertoire", purview)
    joint = np.ones(shape)
    return joint * functools.reduce(
        np.multiply,
        [_single_unit_effect_repertoire(cs, condition, p, direction) for p in purview],
    )


_MAX_REPERTOIRE_SUBSTRATE_SIZE = 63
MAX_REPERTOIRE_SUBSTRATE_SIZE = _MAX_REPERTOIRE_SUBSTRATE_SIZE


_COMPACT_FACTORS_CACHE: dict[
    int, tuple[dict[int, np.ndarray], dict[int, tuple[int, ...]]]
] = {}
_COMPACT_DIR_FACTORS_CACHE: dict[
    tuple[int, str],
    tuple[
        dict[int, np.ndarray],
        dict[int, tuple[int, ...]],
        dict[int, np.ndarray],
        dict[int, tuple[int, ...]],
    ],
] = {}


def _compact_mean(table: np.ndarray, axes: tuple[int, ...]) -> np.ndarray:
    """Average inputs in scalar axis order and drop only those dimensions."""
    if not axes:
        return table
    return _unit_ops.marginalize_out(table, axes).squeeze(axis=axes)


def _extract_compact_from_proper_tpm(
    proper_tpm: Any,
    unit_indices: tuple[int, ...],
    cm: Any,
) -> tuple[dict[int, np.ndarray], dict[int, tuple[int, ...]]]:
    """Extract per-unit ``(tables, inputs)`` in global node indices from a proper TPM."""
    tables: dict[int, np.ndarray] = {}
    inputs: dict[int, tuple[int, ...]] = {}
    for slot, unit in enumerate(unit_indices):
        compact = proper_tpm.compact_factor(slot)
        local_parents = proper_tpm.parents(slot)
        global_parents = tuple(unit_indices[p] for p in local_parents)
        drop_axes = tuple(
            ax
            for ax, (parent, sz) in enumerate(
                zip(global_parents, compact.shape[:-1], strict=True)
            )
            if sz == 1 or not cm[parent, unit]
        )
        inps = tuple(
            parent for ax, parent in enumerate(global_parents) if ax not in drop_axes
        )
        arr = np.asarray(
            _compact_mean(compact, drop_axes),
            dtype=np.float64,
        )
        arr.setflags(write=False)
        tables[unit] = arr
        inputs[unit] = inps
    return tables, inputs


def compact_directional_unit_factors(
    cs: Any,
) -> (
    tuple[
        dict[int, np.ndarray],
        dict[int, tuple[int, ...]],
        dict[int, np.ndarray],
        dict[int, tuple[int, ...]],
    ]
    | None
):
    """Return ``(eff_tables, eff_inputs, cause_tables, cause_inputs)`` without
    NumPy's 64-axis limit.

    Extends :func:`compact_unit_factors` to partitioned systems and proper
    subsets under ``CAUSAL_MARGINALIZATION`` (IIT 4.0 Eq. 4) by reading
    ``proper_effect_marginal`` and ``proper_cause_marginal`` directly in
    compact form and averaging out severed ``cs.cm`` edges.
    """
    shared = compact_unit_factors(cs)
    if shared is not None:
        tables, inputs = shared
        return tables, inputs, tables, inputs

    from pyphi.core.tpm.factored import FactoredTPM
    from pyphi.system import System

    typed_tpm = getattr(cs, "_typed_tpm", None)
    if type(cs) is not System or not isinstance(typed_tpm, FactoredTPM):
        return None

    # A partitioned system uses this path under both background conventions.
    key = (id(cs), _background_conditioning(cs))
    cached = _COMPACT_DIR_FACTORS_CACHE.get(key)
    if cached is not None:
        return cached

    units = tuple(cs.unit_indices)
    cm = cs.cm
    eff_tables, eff_inputs = _extract_compact_from_proper_tpm(
        cs.proper_effect_marginal, units, cm
    )
    cause_tables, cause_inputs = _extract_compact_from_proper_tpm(
        cs.proper_cause_marginal, units, cm
    )
    result = (eff_tables, eff_inputs, cause_tables, cause_inputs)
    _COMPACT_DIR_FACTORS_CACHE[key] = result
    weakref.finalize(cs, _COMPACT_DIR_FACTORS_CACHE.pop, key, None)
    return result


def compact_unit_factors(
    cs: Any,
) -> tuple[dict[int, np.ndarray], dict[int, tuple[int, ...]]] | None:
    """Return compact per-unit ``(tables, inputs)`` avoiding NumPy's 64-axis limit.

    Applies to unpartitioned micro :class:`~pyphi.system.System` instances backed
    by a :class:`~pyphi.core.tpm.factored.FactoredTPM` when either the system
    spans the whole substrate (no background units) or its cause-side background
    convention is ``CONDITION_CURRENT_STATE`` (where cause and effect marginals
    both condition external units at the background reference state).

    Returns ``None`` outside that domain. Cached per ``System`` instance via
    weakref finalization so callers share one extraction.
    """
    from pyphi.core.tpm.factored import FactoredTPM
    from pyphi.system import System

    typed_tpm = getattr(cs, "_typed_tpm", None)
    if (
        type(cs) is not System
        or cs.is_partitioned
        or not isinstance(typed_tpm, FactoredTPM)
    ):
        return None
    has_ext = bool(cs.external_indices)
    # An explicit external_indices=() can still leave a proper subset.
    # Its cause factors use Eq. 4 even when no effect inputs are fixed.
    whole = not has_ext and len(cs.unit_indices) == typed_tpm.n_units
    if not whole and _background_conditioning(cs) != "CONDITION_CURRENT_STATE":
        return None

    cs_id = id(cs)
    cached = _COMPACT_FACTORS_CACHE.get(cs_id)
    if cached is not None:
        return cached

    source_tpm = cs.effect_marginal if has_ext else typed_tpm
    system_set = frozenset(cs.unit_indices)
    cm = cs.cm
    tables: dict[int, np.ndarray] = {}
    inputs: dict[int, tuple[int, ...]] = {}
    for unit in cs.unit_indices:
        compact = source_tpm.compact_factor(unit)
        parents = source_tpm.parents(unit)
        drop_axes = tuple(
            ax
            for ax, (parent, sz) in enumerate(
                zip(parents, compact.shape[:-1], strict=True)
            )
            if sz == 1 or parent not in system_set or not cm[parent, unit]
        )
        inps = tuple(parent for ax, parent in enumerate(parents) if ax not in drop_axes)
        eff = np.asarray(
            _compact_mean(compact, drop_axes),
            dtype=np.float64,
        )
        eff.setflags(write=False)
        tables[unit] = eff
        inputs[unit] = inps

    result = (tables, inputs)
    _COMPACT_FACTORS_CACHE[cs_id] = result
    weakref.finalize(cs, _COMPACT_FACTORS_CACHE.pop, cs_id, None)
    return result


def _compact_unit_effect_vec(
    table: np.ndarray,
    inputs: tuple[int, ...],
    fixed_state: dict[int, int],
) -> np.ndarray:
    """Condition inputs present in ``fixed_state`` and average all others."""
    # Conditioning removes fixed axes. Every axis left except the last
    # is an input. A single multi-axis sum can exceed the φ tolerance
    # even on a binary table with identical rows.
    index = tuple(fixed_state.get(inp, slice(None)) for inp in inputs)
    arr = table[index]
    axes = tuple(range(arr.ndim - 1))
    return np.asarray(_compact_mean(arr, axes), dtype=np.float64)


def compact_cause_repertoire_bundle(
    cs: Any,
    mechanism: tuple[int, ...],
    purview: tuple[int, ...],
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Compute ``(forward, selectivity, unconstrained)`` cause repertoires in
    compact purview-only shape ``tuple(alphabet_sizes[u] for u in sorted(purview))``.

    Mathematically identical to ``(forward_cause_repertoire, cause_repertoire,
    unconstrained_forward_cause_repertoire)`` squeezed to the purview axes,
    without allocating one NumPy axis per substrate unit (so sparse substrates
    scale past NumPy's 64-axis limit).
    """
    extracted = compact_directional_unit_factors(cs)
    if extracted is None:
        _raise_repertoire_ndim_error(len(cs.substrate.factored_tpm.alphabet_sizes))
    assert extracted is not None
    _, _, tables, inputs = extracted
    ordered_purview = tuple(sorted(purview))
    alphabet_sizes = cs.substrate.factored_tpm.alphabet_sizes
    p_shape = tuple(int(alphabet_sizes[u]) for u in ordered_purview)
    if not ordered_purview:
        one = _freeze(np.array([1.0], dtype=np.float64))
        return one, one, one
    _validate_array_size(
        math.prod(p_shape), "forward cause repertoire over purview", ordered_purview
    )
    if not mechanism:
        ones = _freeze(np.ones(p_shape, dtype=np.float64))
        uniform = _freeze(np.full(p_shape, 1.0 / math.prod(p_shape), dtype=np.float64))
        return ones, uniform, ones

    purview_set = frozenset(ordered_purview)
    state = cs.state
    aligned_factors: list[np.ndarray] = []
    for m in mechanism:
        cause_arr = tables[m][..., state[m]]
        inps = inputs[m]
        drop = tuple(ax for ax, inp in enumerate(inps) if inp not in purview_set)
        marg = _compact_mean(cause_arr, drop)
        kept_set = frozenset(inp for inp in inps if inp in purview_set)
        aligned_shape = tuple(
            int(alphabet_sizes[u]) if u in kept_set else 1 for u in ordered_purview
        )
        aligned_factors.append(np.asarray(marg, dtype=np.float64).reshape(aligned_shape))

    fwd = np.ones(p_shape, dtype=np.float64) * functools.reduce(
        np.multiply, aligned_factors
    )
    total = float(fwd.sum())
    if _safe_cause_normalization(fwd, total, len(alphabet_sizes)):
        rep = fwd / total
    else:
        sums = []
        for m, factor in zip(mechanism, aligned_factors, strict=True):
            drop = tuple(ax for ax, u in enumerate(inputs[m]) if u not in purview_set)
            values = _sum_cause_inputs(tables[m][..., state[m]], drop)
            sums.append(values.reshape(factor.shape))
        rep = _cause_product(cs, mechanism, purview_set, p_shape, sums)
    ue = np.full(p_shape, float(fwd.mean()), dtype=np.float64)
    return _freeze(fwd), _freeze(rep), _freeze(ue)


def compact_effect_repertoire(
    cs: Any,
    mechanism: tuple[int, ...],
    purview: tuple[int, ...],
) -> np.ndarray:
    """Compute the effect repertoire in compact purview-only shape."""
    extracted = compact_directional_unit_factors(cs)
    if extracted is None:
        _raise_repertoire_ndim_error(len(cs.substrate.factored_tpm.alphabet_sizes))
    assert extracted is not None
    tables, inputs, _, _ = extracted
    ordered_purview = tuple(sorted(purview))
    alphabet_sizes = cs.substrate.factored_tpm.alphabet_sizes
    p_shape = tuple(int(alphabet_sizes[u]) for u in ordered_purview)
    if not ordered_purview:
        return _freeze(np.array([1.0], dtype=np.float64))
    _validate_array_size(
        math.prod(p_shape), "effect repertoire over purview", ordered_purview
    )
    fixed = {m: int(cs.state[m]) for m in mechanism}
    product: Any = None
    for axis, unit in enumerate(ordered_purview):
        vec = _compact_unit_effect_vec(tables[unit], inputs[unit], fixed)
        view_shape = [1] * len(ordered_purview)
        view_shape[axis] = len(vec)
        aligned = vec.reshape(view_shape)
        product = aligned if product is None else product * aligned
    return _freeze(np.ascontiguousarray(product, dtype=np.float64))


def compact_repertoire(
    cs: Any,
    direction: Direction,
    mechanism: tuple[int, ...],
    purview: tuple[int, ...],
) -> np.ndarray:
    """Compute cause or effect repertoire in compact purview-only shape."""
    if direction == Direction.CAUSE:
        return compact_cause_repertoire_bundle(cs, mechanism, purview)[1]
    if direction == Direction.EFFECT:
        return compact_effect_repertoire(cs, mechanism, purview)
    _validate.direction(direction)
    raise AssertionError("unreachable")


def compact_unconstrained_forward_effect_repertoire(
    cs: Any,
    mechanism: tuple[int, ...],
    purview: tuple[int, ...],
) -> np.ndarray:
    """Compute unconstrained forward effect repertoire in compact purview shape."""
    extracted = compact_directional_unit_factors(cs)
    if extracted is None:
        _raise_repertoire_ndim_error(len(cs.substrate.factored_tpm.alphabet_sizes))
    assert extracted is not None
    tables, inputs, _, _ = extracted
    ordered_purview = tuple(sorted(purview))
    alphabet_sizes = cs.substrate.factored_tpm.alphabet_sizes
    p_shape = tuple(int(alphabet_sizes[u]) for u in ordered_purview)
    if not ordered_purview:
        return _freeze(np.array([1.0], dtype=np.float64))
    _validate_array_size(
        math.prod(p_shape),
        "unconstrained forward effect repertoire over purview",
        ordered_purview,
    )

    mechanism_set = frozenset(mechanism)
    if len(ordered_purview) == 1:
        shared_mech: frozenset[int] = frozenset()
    else:
        seen_once: set[int] = set()
        shared_set: set[int] = set()
        for unit in ordered_purview:
            for inp in inputs[unit]:
                if inp in mechanism_set:
                    if inp in seen_once:
                        shared_set.add(inp)
                    else:
                        seen_once.add(inp)
        shared_mech = frozenset(shared_set)

    if not shared_mech:
        product: Any = None
        for axis, unit in enumerate(ordered_purview):
            vec = _compact_unit_effect_vec(tables[unit], inputs[unit], {})
            view_shape = [1] * len(ordered_purview)
            view_shape[axis] = len(vec)
            aligned = vec.reshape(view_shape)
            product = aligned if product is None else product * aligned
        return _freeze(np.ascontiguousarray(product, dtype=np.float64))

    factors: list[tuple[Any, tuple[Any, ...]]] = []
    sizes: dict[Any, int] = {}
    for unit in ordered_purview:
        inps = inputs[unit]
        drop = tuple(ax for ax, inp in enumerate(inps) if inp not in shared_mech)
        kept = tuple(inp for inp in inps if inp in shared_mech)
        arr = _compact_mean(tables[unit], drop)
        variables = (*(("m", inp) for inp in kept), ("z", unit))
        for inp in kept:
            sizes[("m", inp)] = int(alphabet_sizes[inp])
        sizes[("z", unit)] = int(alphabet_sizes[unit])
        factors.append((np.ascontiguousarray(arr, dtype=np.float64), variables))

    order = _elimination_order(
        [variables for _, variables in factors], sizes, _MAX_FORWARD_ARRAY_ENTRIES
    )
    if order is None:
        split_result = _unconstrained_forward_effect_split_elim(
            factors, sizes, p_shape, _MAX_FORWARD_ARRAY_ENTRIES
        )
        if split_result is not None:
            return split_result
        return _unconstrained_forward_effect_repertoire_by_states(
            cs, mechanism, ordered_purview, _factors=factors, _shape=p_shape
        )
    for variable in order:
        factors = _sum_out(factors, variable, sizes)
    array, variables = _multiply(factors, sizes)
    ascending = sorted(range(len(variables)), key=lambda axis: variables[axis][1])
    return _freeze(np.ascontiguousarray(array.transpose(ascending)).reshape(p_shape))


def _raise_repertoire_ndim_error(n: int) -> Never:
    """Raise a clear error when repertoire axes exceed NumPy's 64-axis limit."""
    raise ValueError(
        f"repertoire computation requires at most "
        f"{_MAX_REPERTOIRE_SUBSTRATE_SIZE} substrate units (got {n}), "
        "because repertoires and full-rank node factors allocate one "
        "NumPy axis per substrate unit (NumPy's limit is 64). "
        "To analyze a smaller subset, condition out fixed units with "
        "substrate.tpm.subtpm(fixed_nodes, fixed_state) and build a "
        "Substrate from the result; use FactoredTPM.row(...) or "
        "Substrate.simulate(...) to work with the full sparse substrate."
    )


def cause_repertoire(
    cs: Any,
    mechanism: tuple[int, ...],
    purview: tuple[int, ...],
    **kwargs: Any,
) -> Any:
    """Cause repertoire πc(z | m) of a mechanism over a purview.

    The distribution over purview (cause) states specified by the mechanism,
    obtained by Bayesian inversion of the per-node cause factors under a
    uniform prior over cause states (Albantakis et al. 2023, Eq. 33).

    Returns
    -------
    numpy.ndarray
        The normalized cause repertoire. An empty purview yields
        ``array([1.0])``; an empty mechanism yields the maximum-entropy
        (unconstrained) distribution over the purview.
    """
    if kwargs:
        raise TypeError(
            f"cause_repertoire got unexpected keyword arguments "
            f"{sorted(kwargs)}; it computes at the system's current state "
            f"and accepts no state overrides"
        )
    if not purview:
        return np.array([1.0])
    if not mechanism:
        alphabet_sizes = cs.substrate.factored_tpm.alphabet_sizes
        if len(alphabet_sizes) > _MAX_REPERTOIRE_SUBSTRATE_SIZE:
            _raise_repertoire_ndim_error(len(alphabet_sizes))
        _validate_array_size(
            math.prod(alphabet_sizes[u] for u in purview), "cause repertoire", purview
        )
        return max_entropy_distribution(
            cs.substrate.unit_indices, purview, alphabet_sizes
        )
    return _cause_repertoire_inner(cs, mechanism, purview)


def effect_repertoire(
    cs: Any,
    mechanism: tuple[int, ...],
    purview: tuple[int, ...],
    mechanism_state: Any | None = None,
    direction: Direction = Direction.EFFECT,
) -> Any:
    """Effect repertoire πe(z | m) of a mechanism over a purview.

    The distribution over purview (effect) states specified by the mechanism,
    formed as the product of the per-node effect factors conditioned on the
    mechanism state (Albantakis et al. 2023, Eq. 29). An empty purview yields
    ``array([1.0])``. When ``mechanism_state`` is ``None`` it is read from
    ``cs.state``; ``direction`` selects which per-node marginal (effect or
    cause) supplies the factors.
    """
    if not purview:
        return np.array([1.0])
    if mechanism_state is None:
        mechanism_state = _utils.state_of(mechanism, cs.state)
    else:
        mechanism_state = tuple(map(_state_index, mechanism_state))
    if len(mechanism_state) != len(mechanism):
        raise ValueError(
            f"mechanism_state has {len(mechanism_state)} entries but the "
            f"mechanism has {len(mechanism)} nodes; provide one state entry "
            "per mechanism node."
        )
    condition = FrozenMap(zip(mechanism, mechanism_state, strict=True))
    return _effect_repertoire_inner(cs, condition, purview, direction)


def repertoire(
    cs: Any,
    direction: Direction,
    mechanism: tuple[int, ...],
    purview: tuple[int, ...],
    **kwargs: Any,
) -> Any:
    if direction == Direction.CAUSE:
        return cause_repertoire(cs, mechanism, purview, **kwargs)
    if direction == Direction.EFFECT:
        return effect_repertoire(cs, mechanism, purview, **kwargs)
    _validate.direction(direction)
    raise AssertionError("unreachable")


def unconstrained_repertoire(
    cs: Any, direction: Direction, purview: tuple[int, ...]
) -> Any:
    return repertoire(cs, direction, (), purview)


def unconstrained_cause_repertoire(cs: Any, purview: tuple[int, ...]) -> Any:
    return cause_repertoire(cs, (), purview)


def unconstrained_effect_repertoire(cs: Any, purview: tuple[int, ...]) -> Any:
    return effect_repertoire(cs, (), purview)


def expand_repertoire(
    cs: Any,
    direction: Direction,
    repertoire_array: Any,
    *,
    new_purview: tuple[int, ...] | None = None,
) -> Any:
    if repertoire_array is None:
        return None
    purview = _dist.purview(repertoire_array)
    if purview is None:
        return None
    expanded_purview = cs.unit_indices if new_purview is None else new_purview
    if not set(purview).issubset(expanded_purview):
        raise ValueError("Expanded purview must contain original purview.")
    non_purview_indices = tuple(set(expanded_purview) - set(purview))
    sizes = cs.substrate.factored_tpm.alphabet_sizes
    entries = repertoire_array.size * math.prod(sizes[u] for u in non_purview_indices)
    _validate_array_size(entries, "expanded repertoire", expanded_purview)
    uc = unconstrained_repertoire(cs, direction, non_purview_indices)
    expanded = repertoire_array * uc
    return _dist.normalize(expanded)


def expand_cause_repertoire(
    cs: Any, repertoire_array: Any, *, new_purview: tuple[int, ...] | None = None
) -> Any:
    return expand_repertoire(
        cs, Direction.CAUSE, repertoire_array, new_purview=new_purview
    )


def expand_effect_repertoire(
    cs: Any, repertoire_array: Any, *, new_purview: tuple[int, ...] | None = None
) -> Any:
    return expand_repertoire(
        cs, Direction.EFFECT, repertoire_array, new_purview=new_purview
    )


def partitioned_repertoire(
    cs: Any,
    direction: Direction,
    partition: Any,
    *,
    mechanism_measure: (
        DistributionMeasure
        | StateAwareMeasure
        | StatefulDistributionMeasure
        | CompositeMeasure
    ),
    **kwargs: Any,
) -> Any:
    """Compute the repertoire of a partitioned mechanism and purview.

    For composite measures (multi-argument signature consuming forward,
    partitioned, and selectivity repertoires at a specific state), the
    result is a scalar product of forward probabilities evaluated at the
    purview state. For other measure shapes, the result is the product
    of per-part repertoires as a distribution.

    Raises
    ------
    FloatingPointError
        For a composite measure, if every part's forward probability is
        positive but their product is below the smallest normal float. The
        partitioned probability can then lose significant bits or round
        to zero, making a possible event look impossible.
    """
    mechanism_state = kwargs.get("mechanism_state")
    if satisfies_composite_measure(mechanism_measure):
        if "state" not in kwargs:
            raise ValueError(
                f"must provide purview state for repertoire distance "
                f"{mechanism_measure.name}"
            )
        purview_state = kwargs.pop("state")
        prs: list[float] = []
        underflow = False
        for part in partition:
            state = _utils.substate(partition.purview, purview_state, part.purview)
            if mechanism_state is not None:
                kwargs["mechanism_state"] = _utils.substate(
                    partition.mechanism, mechanism_state, part.mechanism
                )
            probability = forward_probability(
                cs,
                direction,
                part.mechanism,
                part.purview,
                purview_state=state,
                **kwargs,
            )
            # A whole part may have underflowed before the product across
            # parts. A zero factor in *any* part still makes the result zero.
            if probability == 0.0:
                if not _forward_possible(
                    cs, direction, part.mechanism, part.purview, state, **kwargs
                ):
                    return 0.0
                underflow = True
            prs.append(probability)
        if underflow:
            _raise_forward_underflow()
        return _probability_product(prs)
    # An ordinary cause distribution rejects overrides in cause_repertoire.
    if direction != Direction.EFFECT:
        mechanism_state = None
    mechanism = partition.mechanism if mechanism_state is not None else ()
    # The joint can exceed the limit even when every part fits. Check
    # before computing the parts, only on substrates large enough to matter.
    if cs.substrate.num_states > _MAX_FORWARD_ARRAY_ENTRIES:
        partition = tuple(partition)
        purview = tuple(sorted({u for part in partition for u in part.purview}))
        sizes = cs.substrate.factored_tpm.alphabet_sizes
        _validate_array_size(
            math.prod(sizes[u] for u in purview), "partitioned repertoire", purview
        )
    repertoires = []
    for part in partition:
        if mechanism_state is not None:
            kwargs["mechanism_state"] = _utils.substate(
                mechanism, mechanism_state, part.mechanism
            )
        repertoires.append(
            repertoire(cs, direction, part.mechanism, part.purview, **kwargs)
        )
    return functools.reduce(np.multiply, repertoires)


# ---- forward repertoires + probabilities ----


def forward_cause_repertoire(
    cs: Any,
    mechanism: tuple[int, ...],
    purview: tuple[int, ...],
    purview_state: tuple[int, ...] | None = None,
    mechanism_state: tuple[int, ...] | None = None,
) -> Any:
    """Forward cause repertoire: the probability of the mechanism's state
    given each state of the purview.

    Parameters
    ----------
    cs : System
        The system.
    mechanism : tuple[int, ...]
        The mechanism units.
    purview : tuple[int, ...]
        The purview units.
    purview_state : tuple[int, ...], optional
        A single purview state, in the order of ``purview``. When given,
        only the entry at that state is computed and every other entry is
        ``NaN``.
    mechanism_state : tuple[int, ...], optional
        The mechanism's state, in the order of ``mechanism``. Defaults to
        its current state.

    Returns
    -------
    numpy.ndarray
        The likelihoods p_c(m | z) over the purview states z, in the
        canonical repertoire shape. They are not normalized over z; the
        cause repertoire (Albantakis et al. 2023, Eq. 33) is their
        normalization.

    Notes
    -----
    The units are conditionally independent given the previous state, so
    the likelihood is a product of one factor per mechanism unit,

    .. math::
        p_c(m \\mid z) = \\prod_{a \\in M} p_c(m_a \\mid z),

    in which each factor is the unit's cause conditional with its inputs
    outside the purview averaged. The whole repertoire is therefore the
    product of the per-unit arrays that :func:`cause_repertoire` normalizes,
    and costs one multiplication per mechanism unit rather than one
    repertoire per purview state.
    """
    # Convert Boolean letters before caching. A Boolean mask and an integer
    # index have the same hash but select different entries in NumPy.
    if purview_state is not None:
        purview_state = tuple(map(_state_index, purview_state))
    if mechanism_state is not None:
        mechanism_state = tuple(map(_state_index, mechanism_state))
    return _forward_cause_repertoire_inner(
        cs, mechanism, purview, purview_state, mechanism_state
    )


@functools.partial(_memoize, cache_name="forward_cause_repertoire")
def _forward_cause_repertoire_inner(
    cs: Any,
    mechanism: tuple[int, ...],
    purview: tuple[int, ...],
    purview_state: tuple[int, ...] | None,
    mechanism_state: tuple[int, ...] | None,
) -> Any:
    if mechanism_state is None:
        mechanism_state = _utils.state_of(mechanism, cs.state)
    alphabet_sizes = cs.substrate.factored_tpm.alphabet_sizes
    shape = repertoire_shape(
        cs.substrate.unit_indices, purview, alphabet_sizes=alphabet_sizes
    )
    if not purview:
        # An empty purview constrains nothing; the repertoire is the
        # multiplicative identity, as for ``cause_repertoire``.
        return np.array([1.0]).reshape(shape)
    _validate_array_size(
        math.prod(shape), "forward cause repertoire over purview", purview
    )
    purview_set = frozenset(purview)
    factors = [
        _forward_cause_factor(cs, unit, state, purview_set)
        for unit, state in zip(mechanism, mechanism_state, strict=True)
    ]
    if purview_state is not None:
        # NaN-fill so that the entries that were never computed are loud
        # NaNs rather than plausible numbers.
        result = np.full(shape, np.nan)
        position = dict(zip(purview, purview_state, strict=True))
        index = tuple(position.get(axis, 0) for axis in range(len(shape)))
        probability = 1.0
        for factor in factors:
            probability = (
                probability
                * factor[
                    tuple(
                        i if size != 1 else 0
                        for i, size in zip(index, factor.shape, strict=True)
                    )
                ]
            )
        result[index] = probability
        return result
    if not factors:
        return np.ones(shape)
    # The allocation establishes the full purview shape: a per-unit factor
    # has size 1 on purview units that are not inputs of its unit.
    return np.ones(shape) * functools.reduce(np.multiply, factors)


def _forward_cause_factor(
    cs: Any, unit: int, unit_state: int, purview_set: frozenset[int]
) -> Any:
    """Probability of one unit's state given each purview state, with the
    unit's inputs outside the purview averaged."""
    node = cs._index2unit[unit]
    if unit_state == node.state:
        return _single_unit_cause_repertoire(cs, unit, purview_set)
    return _unit_ops.marginalize_out(
        node.cause_marginal[..., unit_state], node.inputs - purview_set
    )


def forward_effect_repertoire(
    cs: Any,
    mechanism: tuple[int, ...],
    purview: tuple[int, ...],
    **kwargs: Any,
) -> Any:
    """Forward effect repertoire is identical to the effect repertoire."""
    return effect_repertoire(cs, mechanism, purview, **kwargs)


def forward_repertoire(
    cs: Any,
    direction: Direction,
    mechanism: tuple[int, ...],
    purview: tuple[int, ...],
    purview_state: tuple[int, ...] | None = None,
    **kwargs: Any,
) -> Any:
    if direction == Direction.CAUSE:
        return forward_cause_repertoire(cs, mechanism, purview, purview_state, **kwargs)
    if direction == Direction.EFFECT:
        return forward_effect_repertoire(cs, mechanism, purview, **kwargs)
    _validate.direction(direction)
    raise AssertionError("unreachable")


_MAX_FORWARD_SWEEP_STATES = 2**18
"""Largest number of mechanism states that the chunked split-purview BLAS
unconstrained forward effect repertoire will sweep.

Taken only when factor elimination (direct or split-purview) exceeds
:data:`_MAX_FORWARD_ARRAY_ENTRIES`. Working memory is bounded at ~16 MiB
and 18 binary dense units finish in ~10-20 s; above this bound it raises
instead of grinding for minutes or hours."""

_MAX_FORWARD_ARRAY_ENTRIES = 2**24
MAX_FORWARD_ARRAY_ENTRIES = _MAX_FORWARD_ARRAY_ENTRIES
"""Entry limit for a dense repertoire, including expanded and partitioned outputs.

Also bounds individual elimination tables. At eight bytes per entry the
limit is 128 MiB per array. Scalar probabilities require no joint output."""


def _validate_sweep_size(states: int, what: str, over: tuple[int, ...]) -> None:
    """Raise when a full-state sweep would walk more states than it can finish."""
    if states > _MAX_FORWARD_SWEEP_STATES:
        raise ValueError(
            f"{what} over {over} is infeasible at this size: it walks "
            f"{states:,} states, each requiring a full forward repertoire "
            f"(limit {_MAX_FORWARD_SWEEP_STATES:,})"
        )


def _validate_array_size(entries: int, what: str, over: tuple[int, ...]) -> None:
    """Raise when a computation would build an array larger than it may."""
    if entries > _MAX_FORWARD_ARRAY_ENTRIES:
        raise ValueError(
            f"{what} over {over} is infeasible at this size: it needs an "
            f"array of {entries:,} entries (limit "
            f"{_MAX_FORWARD_ARRAY_ENTRIES:,})"
        )


_EFFECT_FACTOR_CACHE: dict[
    int, dict[tuple[int, frozenset[int]], tuple[Any, tuple[Any, ...], dict[Any, int]]]
] = {}


def _marginalized_effect_factor(
    cs: Any, unit: int, kept_inputs: frozenset[int]
) -> tuple[Any, tuple[Any, ...], dict[Any, int]]:
    """Return cached marginalized effect table for ``unit`` keeping ``kept_inputs``."""
    cs_id = id(cs)
    per_system = _EFFECT_FACTOR_CACHE.get(cs_id)
    if per_system is None:
        per_system = {}
        _EFFECT_FACTOR_CACHE[cs_id] = per_system
        weakref.finalize(cs, _EFFECT_FACTOR_CACHE.pop, cs_id, None)
    key = (unit, kept_inputs)
    cached = per_system.get(key)
    if cached is not None:
        return cached
    node = cs._index2unit[unit]
    table = _unit_ops.marginalize_out(node.effect_marginal, node.inputs - kept_inputs)
    inputs = tuple(axis for axis, size in enumerate(table.shape[:-1]) if size != 1)
    variables = (*(("m", axis) for axis in inputs), ("z", unit))
    local_sizes = dict(zip(variables, np.squeeze(table).shape, strict=True))
    array = np.ascontiguousarray(table.reshape([local_sizes[v] for v in variables]))
    array.setflags(write=False)
    result = (array, variables, local_sizes)
    per_system[key] = result
    return result


def unconstrained_forward_effect_repertoire(
    cs: Any, mechanism: tuple[int, ...], purview: tuple[int, ...]
) -> Any:
    """Unconstrained forward effect repertoire: the forward effect repertoire
    averaged uniformly over the mechanism's states.

    Parameters
    ----------
    cs : System
        The system.
    mechanism : tuple[int, ...]
        The mechanism units.
    purview : tuple[int, ...]
        The purview units.

    Returns
    -------
    numpy.ndarray
        The read-only array of

        .. math::
            \\frac{1}{|Ω_M|} \\sum_{m \\in Ω_M} \\prod_{j \\in Z}
            p_e(z_j \\mid m),

        in the canonical repertoire shape.

    Raises
    ------
    ValueError
        If the purview has more than :data:`_MAX_FORWARD_ARRAY_ENTRIES`
        states, or if the purview units' inputs are too densely coupled to
        sum out within that many entries and the mechanism has more than
        :data:`_MAX_FORWARD_SWEEP_STATES` states.

    Notes
    -----
    Each purview unit's factor depends only on the mechanism units that are
    its inputs, so the sum over mechanism states is a sum over a product of
    small tables. It is evaluated by summing out one mechanism unit at a
    time: the factors that depend on the unit are multiplied, the product
    is averaged over the unit's states, and the result replaces them
    (variable elimination). The unit summed out next is the one whose
    product is smallest. The cost is the size of the largest product, which
    for sparsely connected units is far below the number of mechanism
    states: a ring of n units needs arrays of a few dozen entries where
    averaging state by state needs 2ⁿ repertoires.

    Averaging one unit at a time keeps the rounding error at a few units in
    the last place per mechanism unit, whatever the number of states. The
    result can differ from a single mean over all states in the final bits;
    downstream comparisons are tolerance-based.

    Results are not memoized.
    """
    alphabet_sizes = cs.substrate.factored_tpm.alphabet_sizes
    shape = repertoire_shape(
        cs.substrate.unit_indices, purview, alphabet_sizes=alphabet_sizes
    )
    if not purview:
        return _freeze(np.array([1.0]).reshape(shape))
    _validate_array_size(
        math.prod(shape), "unconstrained forward effect repertoire over purview", purview
    )
    mechanism_set = frozenset(mechanism)
    # Any mechanism unit that feeds into at most one purview unit averages
    # independently inside that unit's own factor and never couples purview
    # units; only mechanism units shared by >= 2 purview units enter VE.
    nodes = cs._index2unit
    if len(purview) == 1:
        shared_mech: frozenset[int] = frozenset()
    else:
        seen_once: set[int] = set()
        shared_set: set[int] = set()
        for unit in purview:
            for inp in nodes[unit].inputs:
                if inp in mechanism_set:
                    if inp in seen_once:
                        shared_set.add(inp)
                    else:
                        seen_once.add(inp)
        shared_mech = frozenset(shared_set)

    if not shared_mech:
        # Every purview unit's marginalized factor is 1-D; multiply directly in
        # ascending purview order without building an elimination graph.
        ordered_purview = sorted(purview)
        product: Any = None
        for axis, unit in enumerate(ordered_purview):
            vec, _, _ = _marginalized_effect_factor(cs, unit, frozenset())
            view_shape = [1] * len(ordered_purview)
            view_shape[axis] = len(vec)
            aligned = vec.reshape(view_shape)
            product = aligned if product is None else product * aligned
        return _freeze(np.ascontiguousarray(product).reshape(shape))

    factors: list[tuple[Any, tuple[Any, ...]]] = []
    sizes: dict[Any, int] = {}
    for unit in purview:
        kept = frozenset(nodes[unit].inputs & shared_mech)
        array, variables, local_sizes = _marginalized_effect_factor(cs, unit, kept)
        sizes.update(local_sizes)
        factors.append((array, variables))
    order = _elimination_order(
        [variables for _, variables in factors], sizes, _MAX_FORWARD_ARRAY_ENTRIES
    )
    if order is None:
        split_result = _unconstrained_forward_effect_split_elim(
            factors, sizes, shape, _MAX_FORWARD_ARRAY_ENTRIES
        )
        if split_result is not None:
            return split_result
        return _unconstrained_forward_effect_repertoire_by_states(
            cs, mechanism, purview, _factors=factors
        )
    for variable in order:
        factors = _sum_out(factors, variable, sizes)
    array, variables = _multiply(factors, sizes)
    # Lay the purview units out in ascending order, as in a repertoire.
    ascending = sorted(range(len(variables)), key=lambda axis: variables[axis][1])
    return _freeze(np.ascontiguousarray(array.transpose(ascending)).reshape(shape))


def _multiply(
    factors: Sequence[tuple[Any, tuple[Any, ...]]], sizes: dict[Any, int]
) -> tuple[Any, tuple[Any, ...]]:
    """Multiply labelled arrays, aligning their axes by variable.

    Parameters
    ----------
    factors : Sequence[tuple[numpy.ndarray, tuple]]
        Arrays, each with the variable that every axis ranges over.
    sizes : dict
        The number of states of each variable.

    Returns
    -------
    tuple[numpy.ndarray, tuple]
        The product, and its variables in order of first appearance.
    """
    variables = tuple(dict.fromkeys(v for _, labels in factors for v in labels))
    position = {variable: axis for axis, variable in enumerate(variables)}
    product: Any = None
    for array, labels in factors:
        # Move the factor's axes into the product's order, then insert an
        # axis of size 1 for every variable the factor does not depend on.
        order = sorted(range(len(labels)), key=lambda axis: position[labels[axis]])
        aligned = array.transpose(order).reshape(
            [sizes[v] if v in labels else 1 for v in variables]
        )
        product = aligned if product is None else product * aligned
    return product, variables


def _sum_out(
    factors: list[tuple[Any, tuple[Any, ...]]], variable: Any, sizes: dict[Any, int]
) -> list[tuple[Any, tuple[Any, ...]]]:
    """Average a variable out of a list of labelled arrays.

    The arrays that depend on ``variable`` are replaced by the mean over it
    of their product; the others are returned unchanged.
    """
    touched = [factor for factor in factors if variable in factor[1]]
    if not touched:
        return factors
    product, variables = _multiply(touched, sizes)
    axis = variables.index(variable)
    averaged = product.mean(axis=axis)
    remaining = tuple(v for v in variables if v != variable)
    return [factor for factor in factors if variable not in factor[1]] + [
        (averaged, remaining)
    ]


def _small_elimination_order(
    neighbors: dict[Any, set[Any]],
    entries: Callable[[set[Any]], int],
    max_entries: int,
) -> tuple[list[Any], int] | None:
    """Find a feasible order for a small full contraction, if one exists.

    A path through eliminated vertices connects its surviving endpoints.
    Thus the remaining vertices determine all edges, regardless of the
    order so far. Visit each failed subset just once.
    """
    failed: set[frozenset[Any]] = set()

    def search(graph: dict[Any, set[Any]]) -> tuple[list[Any], int] | None:
        if not graph:
            return [], 0
        remaining = frozenset(graph)
        if remaining in failed:
            return None
        for v, bag in graph.items():
            cost = entries(bag)
            if cost > max_entries:
                continue
            linked = bag - {v}
            rest = graph.copy()
            del rest[v]
            for w in linked:
                rest[w] = (graph[w] | linked) - {v}
            suffix = search(rest)
            if suffix is not None:
                order, total = suffix
                return [v, *order], cost + total
            # If no edges were added, the smaller graph is induced.
            # Any feasible order would restrict to a feasible order there.
            if all(linked <= graph[w] for w in linked):
                break
        failed.add(remaining)
        return None

    return search(neighbors)


def _elimination_order_with_cost(
    scopes: Sequence[tuple[Any, ...]],
    sizes: dict[Any, int],
    max_entries: int,
    *,
    eliminate: frozenset[Any] | None = None,
    _retry: bool = False,
) -> tuple[list[Any], int] | None:
    """Find a bounded elimination order and count total table entries.

    Return ``None`` if no order was found within the per-table limit.
    """

    binary = all(k == 2 for k in sizes.values())

    def entries(variables: set[Any]) -> int:
        """Size of a product, stopping once it exceeds the limit."""
        if binary:
            return 1 << len(variables)
        count = 1
        for v in variables:
            count *= sizes[v]
            if count > max_entries:
                break
        return count

    # Each candidate tracks the union of all scopes containing it, including
    # itself. A single oversized factor precludes every order. Check it before
    # copying its scope into the neighborhood of each candidate.
    neighbors: dict[Any, set[Any]] = {}
    final: set[Any] = set()
    if eliminate is not None and not eliminate:
        final.update(*scopes)
    else:
        for scope in scopes:
            members = set(scope)
            if entries(members) > max_entries:
                return None
            for v in members:
                if v[0] == "m" and (eliminate is None or v in eliminate):
                    neighbors.setdefault(v, set()).update(members)
                else:
                    final.add(v)

    final_entries = entries(final)
    if final_entries > max_entries:
        return None
    total_entries = final_entries if final else 0

    # Sorted insertion breaks equal costs by unit index, including after an
    # update. Only the other variables of the new factor change neighbors.
    costs = {v: entries(neighbors[v]) for v in sorted(neighbors)}

    def retry_choice() -> Any:
        """Minimize the peak over the next two steps, then new edges."""
        ranked = sorted(costs, key=costs.__getitem__)
        over = max_entries + 1

        def key(v: Any) -> tuple[int, int, int]:
            if costs[v] > max_entries:
                return over, 0, 0
            # Only neighbors change cost. Start with the cheapest unaffected
            # variable, then try each affected one with its updated scope.
            bag = neighbors[v]
            second = next((costs[w] for w in ranked if w not in bag), over)
            fill = 0
            for w in bag - {v}:
                new = bag - neighbors[w]
                fill += sizes[w] * sum(sizes[x] for x in new)
                scope = (neighbors[w] | new) - {v}
                second = min(second, entries(scope))
            return max(costs[v], second), fill, second

        return min(costs, key=key)

    # Only on a full retry, save a small graph for exact search.
    # Twelve variables bound the search by 4,095 nonempty subsets.
    initial = (
        {v: neighbors[v].copy() for v in costs} if _retry and len(costs) <= 12 else None
    )
    added_edges = False
    order: list[Any] = []
    while costs:
        if _retry and len(costs) > 1:
            variable = retry_choice()
        else:
            variable = min(costs, key=costs.__getitem__)
        cost = costs.pop(variable)
        if cost > max_entries:
            # Keep split and sweep fallbacks for open axes. With no new
            # edges the rest is an induced subgraph. No first step fits
            # (on retry, no first two steps), ruling out a feasible order.
            if final or not added_edges:
                return None
            if _retry:
                return (
                    None
                    if initial is None
                    else _small_elimination_order(initial, entries, max_entries)
                )
            return _elimination_order_with_cost(
                scopes, sizes, max_entries, eliminate=eliminate, _retry=True
            )
        total_entries += cost
        order.append(variable)
        merged = neighbors.pop(variable)
        merged.remove(variable)
        for v in merged:
            if v in neighbors:
                scope = neighbors[v]
                scope.remove(variable)
                before = len(scope)
                scope.update(merged)
                added_edges = added_edges or len(scope) > before
                costs[v] = entries(scope)
    return order, total_entries


def _elimination_order(
    scopes: Sequence[tuple[Any, ...]],
    sizes: dict[Any, int],
    max_entries: int,
    *,
    eliminate: frozenset[Any] | None = None,
) -> list[Any] | None:
    """Choose the order in which to sum the mechanism variables out.

    Parameters
    ----------
    scopes : Sequence[tuple]
        The variables of each factor. A mechanism variable is ``("m", i)``;
        a purview variable ``("z", j)`` is never summed out.
    sizes : dict
        The number of states of each variable.
    max_entries : int
        The largest product, in entries, that may be formed.
    eliminate : frozenset, optional
        Specific ``("m", ...)`` variables to eliminate; defaults to all
        ``("m", ...)`` variables in ``scopes``.

    Returns
    -------
    list or None
        The mechanism variables in elimination order, or ``None`` if the
        planner finds no order within the limit.

    Notes
    -----
    At each step, sum out the variable whose remaining factors form the
    smallest product by entry count. Break ties by lowest unit index.
    If a full contraction fails after introducing new edges, retry once.
    Minimize the peak size over the next two eliminations. Break ties by
    the total size of new pairwise tables, then the second product size
    and finally unit index. On a cycle with alphabet sizes (3, 2, 3, 4)
    this reduces the peak from 36 to 24 entries. If both heuristics
    fail on a full contraction of at most 12 variables, check feasibility
    by subset search. A larger problem can still have a feasible order
    when the planner declines.
    """
    result = _elimination_order_with_cost(
        scopes, sizes, max_entries, eliminate=eliminate
    )
    return None if result is None else result[0]


def elimination_work_entries(
    scopes: Sequence[tuple[Any, ...]],
    sizes: dict[Any, int],
    max_entries: int = _MAX_FORWARD_ARRAY_ENTRIES,
) -> int | None:
    """Count the chosen order's entries, or return ``None`` if planning fails."""
    result = _elimination_order_with_cost(scopes, sizes, max_entries)
    return None if result is None else result[1]


def _split_purview_halves(
    factors: Sequence[tuple[Any, tuple[Any, ...]]],
    sizes: dict[Any, int],
) -> tuple[
    list[tuple[Any, tuple[Any, ...]]],
    list[tuple[Any, tuple[Any, ...]]],
    list[Any],
]:
    """Partition purview factors into two balanced halves minimizing shared ``m``."""
    n = len(factors)
    mid = n // 2
    by_unit = sorted(range(n), key=lambda idx: factors[idx][1][-1][1])
    candidates: list[list[int]] = [by_unit]

    if n >= 4:
        # Fiedler spectral ordering on the purview co-input adjacency graph
        # finds a small boundary even when unit indices are permuted.
        m_sets = [frozenset(v for v in vs if v[0] == "m") for _, vs in factors]
        adj = np.zeros((n, n), dtype=np.float64)
        for i in range(n):
            mi = m_sets[i]
            for j in range(i + 1, n):
                w = len(mi & m_sets[j])
                if w:
                    adj[i, j] = adj[j, i] = float(w)
        lap = np.diag(adj.sum(axis=1)) - adj
        _, eigvecs = np.linalg.eigh(lap)
        fiedler = [int(i) for i in np.argsort(eigvecs[:, 1])]
        if fiedler != by_unit:
            candidates.append(fiedler)

    best_split: tuple[int, list[int], list[int], list[Any]] | None = None
    for order in candidates:
        left_idx = order[:mid]
        right_idx = order[mid:]
        left_m = {v for i in left_idx for v in factors[i][1] if v[0] == "m"}
        right_m = {v for i in right_idx for v in factors[i][1] if v[0] == "m"}
        shared = sorted(left_m & right_m)
        b_states = math.prod(sizes[v] for v in shared) if shared else 1
        if best_split is None or b_states < best_split[0]:
            best_split = (b_states, left_idx, right_idx, shared)

    assert best_split is not None
    _, left_idx, right_idx, shared = best_split
    return [factors[i] for i in left_idx], [factors[i] for i in right_idx], shared


def _unconstrained_forward_effect_split_elim(
    factors: Sequence[tuple[Any, tuple[Any, ...]]],
    sizes: dict[Any, int],
    shape: Sequence[int],
    max_entries: int,
) -> Any | None:
    """Exact unconstrained forward effect via balanced split-purview elimination + BLAS.

    Eliminates private mechanism variables independently inside each half of
    the purview, keeping only the shared boundary ``B`` open, then contracts
    ``(L @ R) / |Ω_B|`` via BLAS. Returns ``None`` if any intermediate or
    output tensor would exceed ``max_entries``.
    """
    if len(factors) < 2 or math.prod(shape) > max_entries:
        return None
    left_f, right_f, shared_m = _split_purview_halves(factors, sizes)
    shared_set = frozenset(shared_m)
    left_priv = frozenset(v for _, vs in left_f for v in vs if v[0] == "m") - shared_set
    right_priv = (
        frozenset(v for _, vs in right_f for v in vs if v[0] == "m") - shared_set
    )
    order_l = _elimination_order(
        [vs for _, vs in left_f], sizes, max_entries, eliminate=left_priv
    )
    if order_l is None:
        return None
    order_r = _elimination_order(
        [vs for _, vs in right_f], sizes, max_entries, eliminate=right_priv
    )
    if order_r is None:
        return None

    cur_l = list(left_f)
    for var in order_l:
        cur_l = _sum_out(cur_l, var, sizes)
    arr_l, vars_l = _multiply(cur_l, sizes)

    cur_r = list(right_f)
    for var in order_r:
        cur_r = _sum_out(cur_r, var, sizes)
    arr_r, vars_r = _multiply(cur_r, sizes)

    z_l = sorted((v for v in vars_l if v[0] == "z"), key=lambda v: v[1])
    z_r = sorted((v for v in vars_r if v[0] == "z"), key=lambda v: v[1])
    perm_l = [vars_l.index(v) for v in (*z_l, *shared_m)]
    perm_r = [vars_r.index(v) for v in (*shared_m, *z_r)]
    n_zl = math.prod(sizes[v] for v in z_l)
    n_zr = math.prod(sizes[v] for v in z_r)
    n_b = math.prod(sizes[v] for v in shared_m) if shared_m else 1
    mat_l = np.ascontiguousarray(arr_l.transpose(perm_l)).reshape(n_zl, n_b)
    mat_r = np.ascontiguousarray(arr_r.transpose(perm_r)).reshape(n_b, n_zr)
    out = (mat_l @ mat_r) / float(n_b)

    all_z = (*z_l, *z_r)
    out = out.reshape([sizes[v] for v in all_z])
    ascending = sorted(range(len(all_z)), key=lambda ax: all_z[ax][1])
    if ascending != list(range(len(all_z))):
        out = np.ascontiguousarray(out.transpose(ascending))
    return _freeze(out.reshape(shape))


def contract_factor_mean(
    factors: Sequence[tuple[Any, tuple[Any, ...]]],
    sizes: dict[Any, int],
    *,
    max_entries: int = _MAX_FORWARD_ARRAY_ENTRIES,
) -> float | None:
    """Average out all ``("m", ...)`` variables in a factor list by elimination.

    Parameters
    ----------
    factors : Sequence[tuple[numpy.ndarray, tuple]]
        Arrays paired with their variable labels (every label must be an
        ``("m", ...)`` variable to be summed out).
    sizes : dict
        Number of states of each variable.
    max_entries : int, optional
        Largest intermediate array permitted during elimination (defaults to
        :data:`_MAX_FORWARD_ARRAY_ENTRIES`).

    Returns
    -------
    float or None
        The mean of the product of ``factors`` over all variables, or ``None``
        if the elimination order would exceed ``max_entries``.
    """
    order = _elimination_order(
        [variables for _, variables in factors], sizes, max_entries
    )
    if order is None:
        return None
    current = list(factors)
    for variable in order:
        current = _sum_out(current, variable, sizes)
    return math.prod(float(np.asarray(arr).item()) for arr, _ in current)


def _align_log_factors(
    touched: Sequence[tuple[Any, tuple[Any, ...]]],
    sizes: dict[Any, int],
) -> tuple[Any, tuple[Any, ...]]:
    """Sum aligned log-probability arrays across ``touched``."""
    variables = tuple(dict.fromkeys(v for _, labels in touched for v in labels))
    pos = {variable: axis for axis, variable in enumerate(variables)}
    total: Any = None
    for array, labels in touched:
        perm = sorted(range(len(labels)), key=lambda ax: pos[labels[ax]])
        aligned = array.transpose(perm).reshape(
            [sizes[v] if v in labels else 1 for v in variables]
        )
        total = aligned if total is None else total + aligned
    return total, variables


def contract_log_sum_exp(
    log_factors: Sequence[tuple[Any, tuple[Any, ...]]],
    sizes: dict[Any, int],
    *,
    max_entries: int = _MAX_FORWARD_ARRAY_ENTRIES,
) -> float | None:
    """Compute ``ln Σ_x exp(Σ_f log_factor_f(x))`` via log-space elimination.

    Parameters
    ----------
    log_factors : Sequence[tuple[numpy.ndarray, tuple]]
        Natural-log factor arrays paired with their ``("m", ...)`` variable
        labels. Zero probabilities are represented by ``-inf``.
    sizes : dict
        Number of states of each ``("m", ...)`` variable in the full space.
    max_entries : int, optional
        Largest intermediate array permitted during elimination (defaults to
        :data:`_MAX_FORWARD_ARRAY_ENTRIES`).

    Returns
    -------
    float or None
        Exact natural log of the full partition function over ``sizes``, or
        ``None`` if the elimination order exceeds ``max_entries``.
    """
    order = _elimination_order(
        [variables for _, variables in log_factors], sizes, max_entries
    )
    if order is None:
        return None
    current = list(log_factors)
    for variable in order:
        touched = [f for f in current if variable in f[1]]
        if not touched:
            continue
        acc, variables = _align_log_factors(touched, sizes)
        axis = variables.index(variable)
        max_val = np.max(acc, axis=axis, keepdims=True)
        with np.errstate(invalid="ignore"):
            summed = np.sum(np.exp(acc - max_val), axis=axis)
            max_sq = max_val.squeeze(axis=axis)
            lse = np.where(np.isfinite(max_sq), max_sq + np.log(summed), -np.inf)
        remaining = tuple(v for v in variables if v != variable)
        current = [f for f in current if variable not in f[1]] + [(lse, remaining)]
    total = sum(float(np.asarray(arr).item()) for arr, _ in current)
    present = {v for _, vs in log_factors for v in vs}
    for var, sz in sizes.items():
        if var not in present:
            total += math.log(sz)
    return total


def contract_log_posteriors(
    factors: Sequence[tuple[Any, tuple[Any, ...]]],
    sizes: dict[Any, int],
    *,
    at: dict[Any, int] | None = None,
    max_entries: int = _MAX_FORWARD_ARRAY_ENTRIES,
) -> tuple[float, float, dict[Any, int], float] | None:
    """Normalize a product of likelihoods and find its two largest posteriors.

    Parameters
    ----------
    factors : sequence of pairs
        Each pair contains a likelihood and its ordered ``("m", i)`` axes.
        A likelihood is a nonnegative array or a pair of mantissa and
        exponent arrays as returned by ``frexp``.
    sizes : dict
        Alphabet sizes, including those of variables absent from all factors.
    at : dict, optional
        A full assignment at which to evaluate the posterior instead of
        searching for the largest two values.
    max_entries : int, optional
        Maximum number of entries in each intermediate table.

    Returns
    -------
    tuple[float, float, dict, float] or None
        The two largest log posteriors, an assignment attaining the first,
        and the log of the total unnormalized mass. With ``at``, the first
        value is its log posterior and the second is ``-inf``. Zero mass
        gives ``-inf`` for all three logs. Return ``None`` when the chosen
        elimination order exceeds the table limit.

    Notes
    -----
    At each step, summing out a variable gives the remaining likelihood.
    Dividing by this sum gives the conditional distribution of the variable
    given its remaining neighbors. These conditionals multiply to the
    posterior, with a uniform factor for each absent variable. Taking logs
    only after division preserves small differences between likely states
    even when every joint likelihood is tiny.
    """
    from pyphi.core.tpm.marginalization import _frexp_from_array
    from pyphi.core.tpm.marginalization import _frexp_mul
    from pyphi.core.tpm.marginalization import _frexp_sum

    order = _elimination_order([axes for _, axes in factors], sizes, max_entries)
    if order is None:
        return None
    present = set(order)
    log_free = math.fsum(math.log(s) for v, s in sizes.items() if v not in present)
    ln2 = math.log(2.0)
    current = [
        (cells if isinstance(cells, tuple) else _frexp_from_array(cells), axes)
        for cells, axes in factors
    ]

    def conditional(variable: Any) -> tuple[Any, tuple[Any, ...]]:
        """Pass on the marginal and return a log conditional or one entry."""
        nonlocal current
        touched = [f for f in current if variable in f[1]]
        current = [f for f in current if variable not in f[1]]
        scope = tuple(sorted({v for _, axes in touched for v in axes}))
        axis = scope.index(variable)
        remaining = scope[:axis] + scope[axis + 1 :]
        combined = None
        for (m, e), axes in touched:
            shape = tuple(sizes[v] if v in axes else 1 for v in scope)
            perm = sorted(range(len(axes)), key=axes.__getitem__)
            aligned = m.transpose(perm).reshape(shape), e.transpose(perm).reshape(shape)
            combined = aligned if combined is None else _frexp_mul(*combined, *aligned)
        assert combined is not None
        m, e = combined
        mass, powers = _frexp_sum(m, e, axis, keepdims=True)
        current.append(((mass.squeeze(axis), powers.squeeze(axis)), remaining))
        if at is not None:
            # Sum every slice for later variables, but evaluate the log
            # conditional only at the requested assignment.
            index = tuple(_state_index(at[v]) for v in scope)
            cell = m[index]
            if not cell:
                return -math.inf, ()
            parent = (*index[:axis], 0, *index[axis + 1 :])
            log_p = np.log(cell / mass[parent]) + (e[index] - powers[parent]) * ln2
            return log_p, ()

        # Zero-mass slices cannot lie on a supported path. Assign them log zero.
        with np.errstate(divide="ignore"):
            logs = np.log(m / np.where(mass > 0.0, mass, 1.0)) + (e - powers) * ln2
        return np.asarray(logs), scope

    if at is None:
        first, second, assignment = _log_max_top2_in_order(
            (), sizes, order, conditional=conditional
        )
    else:
        terms = (float(conditional(v)[0]) for v in order)
        first, second, assignment = math.fsum(terms), -math.inf, at

    # The remaining scalar factors are the masses of independent components.
    components = [log_free]
    for (m, e), axes in current:
        assert not axes
        if not m.item():
            return -math.inf, -math.inf, assignment, -math.inf
        components.append(math.log(m.item()) + e.item() * ln2)
    return first - log_free, second - log_free, assignment, math.fsum(components)


def contract_log_max_top2(
    log_factors: Sequence[tuple[Any, tuple[Any, ...]]],
    sizes: dict[Any, int],
    *,
    max_entries: int = _MAX_FORWARD_ARRAY_ENTRIES,
) -> tuple[float, float, dict[Any, int]] | None:
    """Compute exact global top-1 and top-2 log-sums plus the argmax assignment.

    Parameters
    ----------
    log_factors : Sequence[tuple[numpy.ndarray, tuple]]
        Natural-log factor arrays paired with their ``("m", ...)`` variable
        labels. Zero probabilities are represented by ``-inf``.
    sizes : dict
        Number of states of each ``("m", ...)`` variable in the full space.
    max_entries : int, optional
        Largest intermediate array permitted during elimination (defaults to
        :data:`_MAX_FORWARD_ARRAY_ENTRIES`).

    Returns
    -------
    tuple[float, float, dict] or None
        ``(top1, top2, assignment)`` where ``top1`` and ``top2`` are the exact
        highest and second-highest values over the entire state space (with
        ``top2 == top1`` when there is a tie) and ``assignment`` maps every
        variable in ``sizes`` to an argmax state; or ``None`` if the
        elimination order exceeds ``max_entries``.
    """
    order = _elimination_order(
        [variables for _, variables in log_factors], sizes, max_entries
    )
    if order is None:
        return None
    return _log_max_top2_in_order(log_factors, sizes, order)


def _log_max_top2_in_order(
    log_factors: Sequence[tuple[Any, tuple[Any, ...]]],
    sizes: dict[Any, int],
    order: Sequence[Any],
    *,
    conditional: Callable[[Any], tuple[Any, tuple[Any, ...]]] | None = None,
) -> tuple[float, float, dict[Any, int]]:
    """Reduce log scores, optionally streaming one conditional per variable.

    A conditional can depend only on its own variable and later variables
    in the supplied order. This permits joint sum and top-two elimination
    without storing a conditional table for each intermediate clique.
    """
    # Each factor carries (top1_arr, top2_arr, variables); raw inputs have no
    # eliminated subtree yet so their runner-up array is -inf.
    current: list[tuple[Any, Any, tuple[Any, ...]]] = [
        (arr, np.full_like(arr, -np.inf, dtype=np.float64), vs)
        for arr, vs in log_factors
    ]
    backpointers: list[tuple[Any, Any, tuple[Any, ...]]] = []
    for variable in order:
        touched = [f for f in current if variable in f[2]]
        if conditional is not None:
            # Its scope already contains every incoming message at this step.
            acc1, variables = conditional(variable)
        elif touched:
            variables = tuple(dict.fromkeys(v for _, _, ls in touched for v in ls))
            acc1 = np.zeros([sizes[v] for v in variables], dtype=np.float64)
        else:
            backpointers.append((variable, np.array(0, dtype=np.intp), ()))
            continue
        pos = {v: ax for ax, v in enumerate(variables)}
        acc2 = None
        for a1, a2, ls in touched:
            perm = sorted(range(len(ls)), key=lambda ax: pos[ls[ax]])
            aligned_shape = [sizes[v] if v in ls else 1 for v in variables]
            b1 = a1.transpose(perm).reshape(aligned_shape)
            b2 = a2.transpose(perm).reshape(aligned_shape)
            next2 = acc1 + b2
            if acc2 is not None:
                next2 = np.maximum(next2, acc2 + b1)
            acc1, acc2 = acc1 + b1, next2
        axis = variables.index(variable)
        if sizes[variable] == 2:
            # Keep the first letter on a tie. The other letter competes
            # with a different assignment in an already eliminated subtree.
            left, right = np.moveaxis(acc1, axis, 0)
            best_idx = right > left
            top1 = np.where(best_idx, right, left)
            top2 = np.where(best_idx, left, right)
        else:
            best_idx = np.argmax(acc1, axis=axis)
            expanded = np.expand_dims(best_idx, axis=axis)
            top1 = np.take_along_axis(acc1, expanded, axis=axis).squeeze(axis=axis)
            masked = acc1.copy()
            np.put_along_axis(masked, expanded, -np.inf, axis=axis)
            top2 = np.max(masked, axis=axis)
        if acc2 is not None:
            top2 = np.maximum(top2, np.max(acc2, axis=axis))
        remaining = tuple(v for v in variables if v != variable)
        backpointers.append((variable, best_idx, remaining))
        current = [f for f in current if variable not in f[2]] + [
            (top1, top2, remaining)
        ]

    tot1 = 0.0
    tot2 = -math.inf
    for a1, a2, _ in current:
        s1 = float(np.asarray(a1).item())
        s2 = float(np.asarray(a2).item())
        tot1, tot2 = tot1 + s1, max(tot1 + s2, tot2 + s1)

    assign: dict[Any, int] = {}
    for variable, best_idx, remaining in reversed(backpointers):
        idx = tuple(assign[v] for v in remaining)
        assign[variable] = int(best_idx[idx]) if remaining else int(best_idx)

    # Any variable absent from every factor has identical score across its states.
    for var, sz in sizes.items():
        if var not in assign:
            assign[var] = 0
            if sz > 1:
                tot2 = tot1
    return tot1, tot2, assign


_UNCONSTRAINED_BLAS_BUFFER_FLOATS = 2_000_000


def _c_strides(sizes: tuple[int, ...]) -> tuple[int, ...]:
    """Return C-order element strides for a tuple of axis lengths."""
    strides = [1] * len(sizes)
    acc = 1
    for i in range(len(sizes) - 1, -1, -1):
        strides[i] = acc
        acc *= sizes[i]
    return tuple(strides)


def _unconstrained_forward_effect_repertoire_by_states(
    cs: Any,
    mechanism: tuple[int, ...],
    purview: tuple[int, ...],
    *,
    _factors: list[tuple[Any, tuple[Any, ...]]] | None = None,
    _shape: tuple[int, ...] | None = None,
) -> Any:
    """Unconstrained forward effect repertoire via chunked split-purview BLAS.

    Splits ``purview`` into two balanced halves ``Z_L`` and ``Z_R`` and
    accumulates ``(1 / |Ω_M|) Σ_m P_L(z_L | m) P_R(z_R | m)`` via chunked
    matrix multiplication ``A @ B`` so working memory stays bounded (~16 MiB)
    while avoiding per-state Python loops.

    Raises
    ------
    ValueError
        If the mechanism has more than :data:`_MAX_FORWARD_SWEEP_STATES`
        states.
    """
    alphabet_sizes = cs.substrate.factored_tpm.alphabet_sizes
    shape = (
        _shape
        if _shape is not None
        else repertoire_shape(
            cs.substrate.unit_indices, purview, alphabet_sizes=alphabet_sizes
        )
    )
    if not purview:
        return _freeze(np.array([1.0]).reshape(shape))
    mech_k = tuple(alphabet_sizes[i] for i in mechanism)
    n_states = math.prod(mech_k)
    _validate_sweep_size(
        n_states, "unconstrained forward effect repertoire over mechanism", mechanism
    )

    ordered_purview = tuple(sorted(purview))
    if _factors is not None:
        by_unit = {variables[-1][1]: (arr, variables) for arr, variables in _factors}
        unit_factors = [by_unit[u] for u in ordered_purview]
    else:
        mech_set = frozenset(mechanism)
        nodes = cs._index2unit
        unit_factors = []
        for unit in ordered_purview:
            kept = frozenset(nodes[unit].inputs & mech_set)
            arr, variables, _ = _marginalized_effect_factor(cs, unit, kept)
            unit_factors.append((arr, variables))

    active_mech = tuple(
        sorted({v[1] for _, variables in unit_factors for v in variables[:-1]})
    )
    if not active_mech:
        product: Any = None
        for axis, (arr, _) in enumerate(unit_factors):
            view_shape = [1] * len(ordered_purview)
            view_shape[axis] = arr.shape[-1]
            aligned = arr.reshape(view_shape)
            product = aligned if product is None else product * aligned
        return _freeze(np.ascontiguousarray(product).reshape(shape))

    active_k = tuple(alphabet_sizes[m] for m in active_mech)
    n_active = math.prod(active_k)
    active_pos = {m: pos for pos, m in enumerate(active_mech)}
    active_strides = _c_strides(active_k)

    # Descriptor per purview unit: (arr_2d, unit_positions, unit_strides, full_identity)
    descs: list[tuple[np.ndarray, tuple[int, ...], tuple[int, ...], bool]] = []
    need_coords = False
    for unit, (arr, variables) in zip(ordered_purview, unit_factors, strict=True):
        k_u = alphabet_sizes[unit]
        arr_2d = np.ascontiguousarray(arr).reshape(-1, k_u)
        unit_mech = tuple(v[1] for v in variables[:-1])
        if unit_mech == active_mech:
            descs.append((arr_2d, (), (), True))
        elif not unit_mech:
            descs.append((arr_2d, (), (), False))
        else:
            need_coords = True
            u_pos = tuple(active_pos[m] for m in unit_mech)
            u_strides = _c_strides(tuple(alphabet_sizes[m] for m in unit_mech))
            descs.append((arr_2d, u_pos, u_strides, False))

    purview_k = tuple(alphabet_sizes[u] for u in ordered_purview)
    if len(ordered_purview) == 1:
        split = 1
    else:
        split = min(
            range(1, len(ordered_purview)),
            key=lambda t: max(math.prod(purview_k[:t]), math.prod(purview_k[t:])),
        )
    left_descs = descs[:split]
    right_descs = descs[split:]
    n_left = math.prod(purview_k[:split])
    n_right = math.prod(purview_k[split:])
    chunk_s = max(
        1, min(n_active, _UNCONSTRAINED_BLAS_BUFFER_FLOATS // max(1, n_left + n_right))
    )

    out = np.zeros((n_left, n_right), dtype=np.float64)
    for start in range(0, n_active, chunk_s):
        end = min(n_active, start + chunk_s)
        batch = end - start
        coords: list[np.ndarray] | None = None
        if need_coords:
            idx = np.arange(start, end, dtype=np.intp)
            coords = [
                (idx // st) % k for st, k in zip(active_strides, active_k, strict=True)
            ]

        def _gather(
            desc: tuple[np.ndarray, tuple[int, ...], tuple[int, ...], bool],
            _start: int = start,
            _end: int = end,
            _batch: int = batch,
            _coords: list[np.ndarray] | None = coords,
        ) -> np.ndarray:
            arr_2d, u_pos, u_strides, is_full = desc
            if is_full:
                return arr_2d[_start:_end]
            if not u_pos:
                return np.broadcast_to(arr_2d, (_batch, arr_2d.shape[1]))
            assert _coords is not None
            sub_idx = _coords[u_pos[0]] * u_strides[0]
            for pos, st in zip(u_pos[1:], u_strides[1:], strict=True):
                sub_idx = sub_idx + _coords[pos] * st
            return arr_2d[sub_idx]

        left_mat = np.ascontiguousarray(_gather(left_descs[0]).T)
        for desc in left_descs[1:]:
            p_j = _gather(desc)
            left_mat = (left_mat[:, None, :] * p_j.T[None, :, :]).reshape(-1, batch)

        if right_descs:
            right_mat = _gather(right_descs[0])
            for desc in right_descs[1:]:
                p_j = _gather(desc)
                right_mat = (right_mat[:, :, None] * p_j[:, None, :]).reshape(batch, -1)
        else:
            right_mat = np.ones((batch, 1), dtype=np.float64)

        out += left_mat @ right_mat

    return _freeze((out / n_active).reshape(shape))


def unconstrained_forward_cause_repertoire(
    cs: Any, mechanism: tuple[int, ...], purview: tuple[int, ...]
) -> Any:
    """Unconstrained forward cause repertoire — see Eq. 32 of the IIT 4.0 paper.

    Since ``m`` is fixed and we average over ``Z``, the per-state
    probabilities are all equal to the mean — fill with that value.

    Results are not memoized. Callers request each ``(mechanism, purview)``
    once, and the work this depends on is cached by
    :func:`forward_cause_repertoire`.
    """
    mean_forward_cause_probability = forward_cause_repertoire(
        cs, mechanism, purview, None
    ).mean()
    alphabet_sizes = cs.substrate.factored_tpm.alphabet_sizes
    result = np.empty(
        repertoire_shape(
            cs.substrate.unit_indices, purview, alphabet_sizes=alphabet_sizes
        )
    )
    result.fill(mean_forward_cause_probability)
    # Read-only like every other repertoire the kernel returns; the memoizing
    # decorator does this for the functions it wraps.
    return _freeze(result)


def unconstrained_forward_repertoire(
    cs: Any,
    direction: Direction,
    mechanism: tuple[int, ...],
    purview: tuple[int, ...],
) -> Any:
    if direction == Direction.CAUSE:
        return unconstrained_forward_cause_repertoire(cs, mechanism, purview)
    if direction == Direction.EFFECT:
        return unconstrained_forward_effect_repertoire(cs, mechanism, purview)
    _validate.direction(direction)
    raise AssertionError("unreachable")


@_memoize
def _forward_factors(
    cs: Any,
    mechanism: tuple[int, ...],
    mechanism_state: tuple[int, ...],
    purview: tuple[int, ...],
    direction: Direction,
) -> tuple[Any, ...]:
    """Reuse the same immutable vectors for every queried outcome."""
    fixed = FrozenMap(zip(mechanism, mechanism_state, strict=True))
    return tuple(
        _single_unit_effect_repertoire(cs, fixed, unit, direction) for unit in purview
    )


def forward_effect_probability(
    cs: Any,
    mechanism: tuple[int, ...],
    purview: tuple[int, ...],
    purview_state: Any,
    *,
    mechanism_state: Any | None = None,
    direction: Direction = Direction.EFFECT,
) -> float:
    """Multiply one entry per target in the order of the supplied units."""
    if not purview:
        return 1.0
    if mechanism_state is None:
        mechanism_state = _utils.state_of(mechanism, cs.state)
    indices = tuple(map(_state_index, mechanism_state))
    probability = 1.0
    n = len(cs.substrate.factored_tpm.alphabet_sizes)
    if n > _MAX_REPERTOIRE_SUBSTRATE_SIZE:
        extracted = compact_directional_unit_factors(cs)
        if extracted is None:
            _raise_repertoire_ndim_error(n)
        effects, effect_inputs, causes, cause_inputs = extracted
        if direction == Direction.CAUSE:
            tables, inputs = causes, cause_inputs
        elif direction == Direction.EFFECT:
            tables, inputs = effects, effect_inputs
        else:
            _validate.direction(direction)
            raise AssertionError("unreachable")
        condition = dict(zip(mechanism, indices, strict=True))
        for unit, state in zip(purview, purview_state, strict=True):
            vector = _compact_unit_effect_vec(tables[unit], inputs[unit], condition)
            probability *= vector.item(_state_index(state))
    else:
        factors = _forward_factors(cs, mechanism, indices, purview, direction)
        for factor, state in zip(factors, purview_state, strict=True):
            probability *= factor.item(_state_index(state))
    return probability


def forward_cause_probability(
    cs: Any,
    mechanism: tuple[int, ...],
    purview: tuple[int, ...],
    purview_state: Any,
    mechanism_state: Any | None = None,
) -> float:
    """Evaluate the mechanism receivers using the cause-side input marginals."""
    if mechanism_state is None:
        mechanism_state = _utils.state_of(mechanism, cs.state)
    return forward_effect_probability(
        cs,
        purview,
        mechanism,
        mechanism_state,
        mechanism_state=purview_state,
        direction=Direction.CAUSE,
    )


def forward_probability(
    cs: Any,
    direction: Direction,
    mechanism: tuple[int, ...],
    purview: tuple[int, ...],
    purview_state: Any,
    **kwargs: Any,
) -> float:
    if direction == Direction.CAUSE:
        return forward_cause_probability(cs, mechanism, purview, purview_state, **kwargs)
    if direction == Direction.EFFECT:
        return forward_effect_probability(
            cs, mechanism, purview, purview_state, **kwargs
        )
    _validate.direction(direction)
    raise AssertionError("unreachable")


def _forward_possible(
    cs: Any,
    direction: Direction,
    mechanism: tuple[int, ...],
    purview: tuple[int, ...],
    purview_state: Any,
    mechanism_state: Any | None = None,
) -> bool:
    """Check support on each conditioned unit slice before any averaging."""
    if mechanism_state is None:
        mechanism_state = _utils.state_of(mechanism, cs.state)
    mechanism_state = map(_state_index, mechanism_state)
    purview_state = map(_state_index, purview_state)
    if direction == Direction.CAUSE:
        fixed = dict(zip(purview, purview_state, strict=True))
        targets = zip(mechanism, mechanism_state, strict=True)
    else:
        fixed = dict(zip(mechanism, mechanism_state, strict=True))
        targets = zip(purview, purview_state, strict=True)

    def possible(unit: int, value: int, table: Any, axes: tuple[int, ...]) -> bool:
        if direction == Direction.CAUSE:
            tail = _cause_tail(cs, unit, value)
            if tail is not None:
                m, _, parents = tail
                return bool(np.any(m[tuple(fixed.get(u, slice(None)) for u in parents)]))
        index = tuple(
            fixed.get(u, slice(None)) if table.shape[k] > 1 else 0
            for k, u in enumerate(axes)
        )
        return bool(np.any(table[(*index, value)]))

    if len(cs.substrate.factored_tpm.alphabet_sizes) > _MAX_REPERTOIRE_SUBSTRATE_SIZE:
        extracted = compact_directional_unit_factors(cs)
        assert extracted is not None
        effects, effect_inputs, causes, cause_inputs = extracted
        tables, inputs = (
            (causes, cause_inputs)
            if direction == Direction.CAUSE
            else (effects, effect_inputs)
        )
        for unit, value in targets:
            if not possible(unit, value, tables[unit], inputs[unit]):
                return False
    else:
        for unit, value in targets:
            node = cs._index2unit[unit]
            table = (
                node.cause_marginal
                if direction == Direction.CAUSE
                else node.effect_marginal
            )
            if not possible(unit, value, table, tuple(range(table.ndim - 1))):
                return False
    return True


def _raise_forward_underflow(quantity: str = "the forward probability") -> Never:
    """Report a supported event below the normal floating-point range."""
    raise FloatingPointError(
        f"{quantity} is below the smallest normal float ({_SMALLEST_NORMAL:.3g}). "
        "The true probability is not zero. Computing a likelihood ratio "
        "with this value can lose precision."
    )


def checked_forward_probability(
    cs: Any,
    direction: Direction,
    mechanism: tuple[int, ...],
    purview: tuple[int, ...],
    purview_state: Any,
) -> float:
    """Return the forward probability for a scalar likelihood ratio.

    Raises
    ------
    FloatingPointError
        If the product of positive factors is below the smallest normal float.
    """
    probability = forward_probability(cs, direction, mechanism, purview, purview_state)
    if probability >= _SMALLEST_NORMAL:
        return probability
    if probability == 0.0 and not _forward_possible(
        cs, direction, mechanism, purview, purview_state
    ):
        return 0.0
    _raise_forward_underflow()


# ---- info / phi ----


def cause_info(
    cs: Any, mechanism: tuple[int, ...], purview: tuple[int, ...], **kwargs: Any
) -> float:
    """Cause information — distance between cause repertoire and unconstrained."""
    return _repertoire_distance(
        cause_repertoire(cs, mechanism, purview),
        unconstrained_cause_repertoire(cs, purview),
        direction=Direction.CAUSE,
        **kwargs,
    )


def effect_info(
    cs: Any, mechanism: tuple[int, ...], purview: tuple[int, ...], **kwargs: Any
) -> float:
    """Effect information — distance between effect repertoire and unconstrained."""
    return _repertoire_distance(
        effect_repertoire(cs, mechanism, purview),
        unconstrained_effect_repertoire(cs, purview),
        direction=Direction.EFFECT,
        **kwargs,
    )


def cause_effect_info(
    cs: Any, mechanism: tuple[int, ...], purview: tuple[int, ...], **kwargs: Any
) -> float:
    """Cause-effect information — minimum of cause and effect information."""
    return min(
        cause_info(cs, mechanism, purview, **kwargs),
        effect_info(cs, mechanism, purview, **kwargs),
    )


def _composite_specification_values(
    direction: Direction,
    selectivity: Any,
    forward: Any,
    unconstrained: Any,
    measure: CompositeMeasure,
) -> Any:
    """Evaluate the specification without losing the cause likelihood ratio."""
    if (
        direction == Direction.CAUSE
        and measure is generalized_intrinsic_difference
        and unconstrained.item(0) < _SMALLEST_NORMAL
    ):
        # With a uniform prior, f(z) / mean(f) = |Ω| π_c(z | m).
        # The normalized cause repertoire retains this ratio even when
        # all the raw likelihoods underflow. Keep the raw arrays on the
        # StateSpecification and pass them unchanged to other measures.
        return measure(selectivity, 1.0 / selectivity.size, selectivity)
    return measure(forward, unconstrained, selectivity)


def intrinsic_specification_from_repertoires(
    direction: Direction,
    purview: tuple[int, ...],
    selectivity_repertoire: Any,
    forward_repertoire: Any,
    unconstrained_repertoire: Any,
    *,
    specification_measure: CompositeMeasure,
) -> Any:
    """Find the specified state and its tie family from precomputed repertoires.

    Evaluates a composite ``specification_measure`` vectorized over the full
    purview state space without recomputing its three input repertoires.
    """
    dist = _composite_specification_values(
        direction,
        selectivity_repertoire,
        forward_repertoire,
        unconstrained_repertoire,
        specification_measure,
    )
    assert not isinstance(dist, (int, float)), (
        "Distance measures should return array when state is None"
    )
    return _specification_from_maxima(
        direction,
        purview,
        forward_repertoire,
        unconstrained_repertoire,
        _state_maxima(dist),
    )


class _StateMaxima(NamedTuple):
    """One purview's scores and the indices tied at their maximum."""

    shape: tuple[int, ...]
    indices: np.ndarray
    scores: np.ndarray
    runner_index: int | None
    runner_information: float | None


def _state_maxima(dist: np.ndarray) -> _StateMaxima:
    """Find ties once in little-endian order, before building state objects."""
    dist = np.asarray(dist, dtype=float).squeeze()
    flat = dist.ravel(order="F")
    tied_indices = np.flatnonzero(numerics.eq_mask(flat, float(flat.max())))
    winner_index = int(tied_indices[0])
    if flat.size > 1:
        # The highest raw value among non-winner states; ties go to the first
        # occurrence in enumeration order, matching a stable descending sort.
        if winner_index == 0:
            runner_index = 1 + int(flat[1:].argmax())
        elif winner_index == flat.size - 1:
            runner_index = int(flat[:-1].argmax())
        else:
            left_idx = int(flat[:winner_index].argmax())
            right_idx = winner_index + 1 + int(flat[winner_index + 1 :].argmax())
            runner_index = left_idx if flat[left_idx] >= flat[right_idx] else right_idx
        runner_information = float(flat[runner_index])
    else:
        runner_index = runner_information = None
    # Advanced indexing copies just the tied scores. A deferred family
    # must not pin the entire purview distribution or its GID batch.
    return _StateMaxima(
        dist.shape, tied_indices, flat[tied_indices], runner_index, runner_information
    )


def _specification_from_maxima(
    direction: Direction,
    purview: tuple[int, ...],
    forward_repertoire: Any,
    unconstrained_repertoire: Any,
    maxima: _StateMaxima,
) -> StateSpecification:
    """Build the family from the original scores, including the raw runner-up."""

    def flat_state(index: int) -> tuple[int, ...]:
        coords: list[int] = []
        for size in maxima.shape:
            index, coord = divmod(index, size)
            coords.append(coord)
        return tuple(coords)

    tied_states = [
        (flat_state(int(i)), float(value))
        for i, value in zip(maxima.indices, maxima.scores, strict=True)
    ]
    return _build_state_specification(
        direction,
        purview,
        tied_states,
        forward_repertoire,
        unconstrained_repertoire,
        None if maxima.runner_index is None else flat_state(maxima.runner_index),
        maxima.runner_information,
    )


def intrinsic_specification(
    cs: Any,
    direction: Direction,
    mechanism: tuple[int, ...],
    purview: tuple[int, ...],
    *,
    specification_measure: (
        DistributionMeasure
        | StateAwareMeasure
        | StatefulDistributionMeasure
        | CompositeMeasure
    ),
    states: Any | None = None,
) -> Any:
    """Find the specified state: the purview state that maximizes
    ``specification_measure``, the intrinsic specification under IIT 4.0
    (Mayner et al. 2026, Eq. 12).

    Composite measures take the multi-argument path (forward, partitioned,
    selectivity repertoires evaluated at a state); other measure shapes
    fall through to :func:`repertoire_distance`.

    States whose intrinsic specification ties the maximum within
    ``config.numerics.precision`` form the tie family (available via the
    returned specification's ``ties``); the returned specification is the
    first tied state in enumeration order.
    """
    full_state_space = states is None

    if satisfies_composite_measure(specification_measure):
        composite = cast(CompositeMeasure, specification_measure)
        if (
            len(cs.substrate.factored_tpm.alphabet_sizes)
            > _MAX_REPERTOIRE_SUBSTRATE_SIZE
        ):
            if direction == Direction.CAUSE:
                rep, selectivity_repertoire, unconstrained_rep = (
                    compact_cause_repertoire_bundle(cs, mechanism, purview)
                )
            elif direction == Direction.EFFECT:
                selectivity_repertoire = rep = compact_effect_repertoire(
                    cs, mechanism, purview
                )
                unconstrained_rep = compact_unconstrained_forward_effect_repertoire(
                    cs, mechanism, purview
                )
            else:
                _validate.direction(direction)
                raise AssertionError("unreachable")
        else:
            selectivity_repertoire = repertoire(cs, direction, mechanism, purview)
            rep = forward_repertoire(cs, direction, mechanism, purview, None)
            unconstrained_rep = unconstrained_forward_repertoire(
                cs, direction, mechanism, purview
            )
        if full_state_space:
            return intrinsic_specification_from_repertoires(
                direction,
                purview,
                selectivity_repertoire,
                rep,
                unconstrained_rep,
                specification_measure=composite,
            )
        dist = _composite_specification_values(
            direction, selectivity_repertoire, rep, unconstrained_rep, composite
        )
        assert not isinstance(dist, (int, float)), (
            "Distance measures should return array when state is None"
        )
        dist = dist.squeeze()

        def evaluate_state(state: Any) -> float:
            return float(dist[state])
    else:
        rep = repertoire(cs, direction, mechanism, purview)
        unconstrained_rep = unconstrained_repertoire(cs, direction, purview)

        def evaluate_state(state: Any) -> float:
            return _repertoire_distance(
                rep,
                unconstrained_rep,
                state=state,
                repertoire_distance=specification_measure,
            )

    if states is None:
        alphabet_sizes = cs.substrate.factored_tpm.alphabet_sizes
        purview_k = tuple(alphabet_sizes[i] for i in purview)
        states = list(_utils.all_states(purview_k))
    else:
        # A state indexes one entry. Lists and Boolean letters would
        # otherwise select rows or masks and can also be unhashable.
        states = (tuple(map(_state_index, state)) for state in states)

    state_to_information = {state: evaluate_state(state) for state in states}
    # The raw maximum anchors the tie cluster; membership is tolerance-based,
    # so states whose values differ from the maximum only by float-path noise
    # still join the family. The winner is the first tied state in enumeration
    # order, which keeps the selection independent of that noise.
    max_information = max(state_to_information.values())
    tied_states = [
        (state, information)
        for state, information in state_to_information.items()
        if numerics.eq(information, max_information)
    ]
    winner_state = tied_states[0][0]
    ranked = sorted(state_to_information.items(), key=lambda kv: kv[1], reverse=True)
    runner_up = next(
        ((state, value) for state, value in ranked if state != winner_state),
        None,
    )
    if runner_up is not None:
        runner_up_state = runner_up[0]
        runner_up_information = float(runner_up[1])
    else:
        runner_up_state = runner_up_information = None
    return _build_state_specification(
        direction,
        purview,
        tied_states,
        rep,
        unconstrained_rep,
        runner_up_state,
        runner_up_information,
    )


def _build_state_specification(
    direction: Direction,
    purview: tuple[int, ...],
    tied_states: list[tuple[tuple[int, ...], float]],
    rep: Any,
    unconstrained_rep: Any,
    runner_up_state: tuple[int, ...] | None,
    runner_up_information: float | None,
) -> Any:
    """Build the tie family of state specifications and return the winner."""
    # set_ties freezes its input with tuple(). Share one immutable family
    # across all k members instead of copying k references for each member.
    ties = tuple(
        StateSpecification(
            direction=direction,
            purview=purview,
            state=state,
            intrinsic_specification=float(information),
            repertoire=rep,
            unconstrained_repertoire=unconstrained_rep,
            runner_up_state=runner_up_state,
            runner_up_intrinsic_specification=runner_up_information,
        )
        for state, information in tied_states
    )
    for tie in ties:
        tie.set_ties(ties)
    return ties[0]


# ---- purview enumeration (kernel) ----


_PURVIEW_CACHE = ContentCache("kernel.potential_purviews")
"""Candidate purviews, keyed on what they depend on: a system's connectivity
and units. Shared by every system with the same connectivity and units,
whatever its state or transition probabilities."""


def _effective_cm(cs: Any) -> Any:
    """Return effective connectivity (TPM-implied edges within ``cs.cm``)."""
    cm = getattr(cs, "_effective_cm", None)
    return cs.cm if cm is None else cm


def _cm_fingerprint_bytes(cs: Any, cm: Any) -> bytes:
    import hashlib

    arr = np.asarray(cm)
    h = hashlib.blake2b(digest_size=24)
    h.update(str(arr.shape[0]).encode())
    h.update(b"|")
    h.update(np.asarray(cs.unit_indices, dtype=np.int64).tobytes())
    h.update(b"|")
    h.update((arr != 0).tobytes())
    return h.digest()


def _purview_fingerprint(cs: Any) -> bytes:
    """Identify the effective connectivity and units of a system."""
    fp = getattr(cs, "_purview_fingerprint", None)
    if fp is not None:
        return fp
    return _cm_fingerprint_bytes(cs, _effective_cm(cs))


def reachable_units(
    cm: Any, direction: Direction, mechanism: tuple[int, ...], units: tuple[int, ...]
) -> tuple[int, ...]:
    """Return the units connected to any mechanism unit in ``direction``.

    Any other unit is isolated from the mechanism, so it cannot belong to an
    irreducible purview.
    """
    rows, bits = _connectivity._cm_masks(cm)
    if direction == Direction.EFFECT:
        mech_out = 0
        for i in mechanism:
            mech_out |= rows[i]
        return tuple(j for j in units if mech_out & bits[j])
    if direction == Direction.CAUSE:
        mech_mask = 0
        for i in mechanism:
            mech_mask |= bits[i]
        return tuple(j for j in units if rows[j] & mech_mask)
    _validate.direction(direction)
    raise AssertionError("unreachable")


def potential_purviews(
    cs: Any,
    direction: Direction,
    mechanism: tuple[int, ...],
    purviews: Any | None = None,
    max_order: int | None = None,
    *,
    purview_indices: tuple[int, ...] | None = None,
) -> tuple[tuple[int, ...], ...]:
    """Return all purviews that could belong to the MIC or MIE.

    A purview is a candidate for the maximally irreducible cause (MIC) or
    effect (MIE) only if it is not trivially reducible. Purviews that are
    trivially reducible against the (possibly cut) connectivity matrix of
    this candidate system are filtered out.

    Parameters
    ----------
    cs : System
        The candidate system.
    direction : Direction
        ``CAUSE`` or ``EFFECT``.
    mechanism : tuple[int, ...]
        The mechanism.
    purviews : Iterable[tuple[int, ...]], optional
        Restrict the candidates to these purviews.
    max_order : int, optional
        Restrict the candidates to purviews of at most this many units.
    purview_indices : tuple[int, ...], optional
        Eligible units on the purview side of a transition. Applied before
        enumerating subsets, independently of mechanism membership.

    Returns
    -------
    tuple[tuple[int, ...], ...]
        The candidate purviews in canonical order: by size, then
        lexicographically by unit indices. The order does not depend on the
        order of an explicit ``purviews`` argument.

    Notes
    -----
    Only subsets of the system's own units are enumerated. An explicit
    list restricts connectivity checks to the named purviews, intersected
    with the system and any order cap, without enumerating other subsets.

    The search for a maximally irreducible cause or effect reports the first
    of several purviews tied at the maximum, so the order of the candidates
    decides which tied purview is the reported one. A canonical order makes
    that choice a stated rule (the smallest tied purview, and among equally
    small ones the lexicographically first) rather than an accident of set
    iteration order.

    With ``cache_potential_purviews`` set, systems with the same connectivity
    and units share the immutable tuple of unrestricted candidates at each
    order cap. Explicit requests bypass this cache.
    """
    # Apart from an empty mechanism and an explicit list with no valid
    # purview, an empty result always comes from connectivity. The reason
    # attached to a null MICE (``pyphi.formalism.queries._null_mice_reason``)
    # depends on this. Purviews that the transition probabilities rule out
    # are left out later, by ``pyphi.formalism.iit4._dependence``.
    # Explicit transition purview indices (actual causation) keep declared
    # connectivity; system purview searches use effective TPM connectivity so
    # unused declared edges cannot introduce constant-unit purview ties.
    cm = cs.cm if purview_indices is not None else _effective_cm(cs)
    if purview_indices is not None:
        purview_indices = tuple(
            sorted(set(cs.unit_indices).intersection(purview_indices))
        )
    if purviews is not None:
        candidates = _utils.explicit_subsets(
            cs.unit_indices if purview_indices is None else purview_indices,
            purviews,
            max_size=max_order,
        )
        if not candidates or not mechanism:
            return ()
        _validate.direction(direction)
        return tuple(irreducible_purviews(cm, direction, mechanism, candidates))

    def compute() -> tuple[tuple[int, ...], ...]:
        if not mechanism or (max_order is not None and max_order <= 0):
            return ()
        units = (
            tuple(sorted(cs.unit_indices))
            if purview_indices is None
            else purview_indices
        )
        reachable = reachable_units(cm, direction, mechanism, units)
        if not reachable:
            return ()
        # Bipartite connectivity is monotone in the purview: if ``mechanism``
        # is already block-reducible against all reachable units, no subset can
        # be irreducible.
        _from, to = direction.order(mechanism, reachable)
        if _connectivity.block_reducible(cm, _from, to):
            return ()
        if len(mechanism) == 1:
            return tuple(_utils.powerset(reachable, nonempty=True, max_size=max_order))
        candidates = _utils.powerset(reachable, nonempty=True, max_size=max_order)
        return tuple(
            sorted(
                irreducible_purviews(cm, direction, mechanism, candidates),
                key=lambda purview: (len(purview), purview),
            )
        )

    fingerprint = (
        _purview_fingerprint(cs)
        if purview_indices is None
        else _cm_fingerprint_bytes(cs, cs.cm)
    )
    _PURVIEW_CACHE.observe(cs, fingerprint)
    return _PURVIEW_CACHE.get_or_compute(
        fingerprint,
        (direction, mechanism, max_order, purview_indices),
        compute,
        store=config.infrastructure.cache_potential_purviews,
    )


def null_distinction(cs: Any) -> Any:
    """Return the null distinction — the point identified with the
    unconstrained cause and effect repertoires of the candidate system.
    """
    cause_rep = cause_repertoire(cs, (), ())
    effect_rep = effect_repertoire(cs, (), ())
    cause = MaximallyIrreducibleCause(_null_ria(Direction.CAUSE, (), (), cause_rep))
    effect = MaximallyIrreducibleEffect(_null_ria(Direction.EFFECT, (), (), effect_rep))
    return Distinction(mechanism=(), cause=cause, effect=effect)


def indices2units(cs: Any, indices: tuple[int, ...]) -> Any:
    """Return the :class:`~pyphi.models.state_specification.UnitState` objects
    for these indices.

    Raises
    ------
    ValueError
        If ``indices`` is not a subset of the System's unit indices.
    """
    if set(indices) - set(cs.unit_indices):
        raise ValueError("`indices` must be a subset of the System's indices.")
    by_index = {unit.index: unit for unit in cs.units}
    return tuple(by_index[n] for n in indices)
