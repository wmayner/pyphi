"""Cause and effect repertoires, and quantities computed from them.

A *repertoire* is a probability distribution over the states of some units of a
system, the *purview*, given the current state of other units, the *mechanism*. A
cause repertoire is over the purview's previous states and an effect repertoire is
over its next states. φ values are computed by comparing repertoires.

The usual way to call these functions is through :class:`~pyphi.system.System`,
which has a method of the same name for each of the following:

- ``cause_repertoire``, ``effect_repertoire``: the probability of each previous or
  next state of the purview, given the mechanism's state.
- ``unconstrained_cause_repertoire``, ``unconstrained_effect_repertoire``: the same
  without a mechanism.
- ``partitioned_repertoire``: the same when a partition cuts the mechanism and
  purview into independent parts.
- ``expand_cause_repertoire``, ``expand_effect_repertoire``: a repertoire extended to
  more units.
- ``forward_cause_repertoire``: the probability of the mechanism's current state,
  given each previous state of the purview. Bayes' rule turns it into the cause
  repertoire. ``forward_effect_repertoire`` is the effect repertoire itself.
- ``unconstrained_forward_cause_repertoire``,
  ``unconstrained_forward_effect_repertoire``: averages of the forward probabilities
  over all states of the units that they are conditional on.
- ``forward_cause_probability``, ``forward_effect_probability``: single entries of the
  forward repertoires.
- ``intrinsic_specification``: the purview state that the mechanism specifies.
- ``potential_purviews``: the purviews that a mechanism could be irreducible over.
- ``cause_info``, ``effect_info``, ``cause_effect_info``: the information measures of
  IIT 3.0.

``repertoire``, ``unconstrained_repertoire`` and other functions without "cause" or
"effect" in their names take the :class:`~pyphi.direction.Direction` as an argument.

In these functions the system comes first, as ``cs``, and the mechanism and purview
are tuples of unit indices in ascending order. The methods of ``System`` also accept
unit labels, in any order.

Notes
-----
A repertoire is an array with one axis per unit of the *substrate*. The axis of a
purview unit has one entry for each of its states, and every other axis has size 1.
Because a NumPy array can have at most 64 axes, the substrate can have at most 63
units. For larger substrates the ``compact_*`` functions return arrays with axes for
the purview's units only.

Results are cached, and systems with equal contents share them. They are deleted when
the last such system is, or earlier if memory runs short. Cached arrays are read-only.
The option ``config.infrastructure.cache_repertoires`` turns caching off.

Averages over the states of many units are computed one unit at a time, without ever
building a table of all states (variable elimination). The functions that do this
represent a product as a list of *factors*. A factor is an array paired with the
variables that its axes range over: ``("m", i)`` for the state of mechanism unit
``i``, and ``("z", j)`` for that of purview unit ``j``.

Examples
--------
Unit 0 of this system is an OR gate with units 1 and 2 as inputs. It is ON, so they
cannot both have been off:

>>> import pyphi
>>> system = pyphi.examples.basic_system()
>>> repertoire = system.cause_repertoire((0,), (1, 2))
>>> repertoire.shape
(1, 2, 2)
>>> repertoire.squeeze().round(3)
array([[0.   , 0.333],
       [0.333, 0.333]])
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
    """The parts of a system that are needed to compute a cause repertoire."""

    @property
    def state(self) -> tuple[int, ...]: ...

    @property
    def _index2unit(self) -> Mapping[int, _UnitFactors]: ...


# One ContentCache per memoized function name.
_kernel_caches: dict[str, ContentCache] = {}

_UNSET: Any = object()


def _background_conditioning(cs: Any) -> str:
    """Return how a system treats the previous states of its background units.

    This is the system's own setting or, if it has none, the configured one
    (``config.formalism.iit.background_conditioning``). It is part of every cache key.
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
    """Do not store the repertoires that are computed in a ``with`` block.

    Repertoires that were stored before are still used. This applies only to the current
    thread, or the current task under ``asyncio``.

    Notes
    -----
    Use this for a loop over every state of a mechanism or purview, in which each
    repertoire is needed only once. For ``n`` binary units, storing them all could take
    4ⁿ entries that would never be read again.
    """
    token = _transient.set(True)
    try:
        yield
    finally:
        _transient.reset(token)


def _freeze(result: Any) -> Any:
    """Make an array read-only. Any other value is returned as it is."""
    if isinstance(result, np.ndarray):
        return _utils.np_immutable(result)
    return result


def _memoize(fn: Callable, *, cache_name: str | None = None) -> Callable:
    """Cache a function of a system, sharing the results between equal systems.

    Systems are equal if they have the same content, whatever their unit labels. Their
    results are deleted when the last of them is, and the least recently used ones
    earlier if memory reaches the configured limit. Nothing is stored if
    ``config.infrastructure.cache_repertoires`` is false or within
    :func:`transient_repertoires`. Returned arrays are read-only.

    The way that background units are treated is part of the key, so results for one
    setting are never used for another.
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
    """Return the number of cached results of each function.

    Returns
    -------
    dict
        For each function's name, a dictionary with the number of results as
        ``"size"``.
    """
    return {name: {"size": c.size} for name, c in _kernel_caches.items()}


def clear_caches(cs: Any | None = None) -> None:
    """Delete cached results.

    Parameters
    ----------
    cs : System, optional
        Delete only the results of this system, which it shares with any equal
        ones. ``None`` deletes all results.
    """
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
    """Return the probability of a mechanism unit's state given each purview state.

    The unit's inputs outside the purview are averaged out. The result is not
    normalized. :func:`_cause_repertoire_inner` multiplies the results for all units of
    the mechanism and normalizes the product. The axis of a purview unit that is not an
    input has size 1.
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
    """Return the distribution of a purview unit's next state given a mechanism's state.

    ``condition`` gives the state of each mechanism unit. The unit's other inputs are
    averaged out. The result has the shape of a repertoire over this one unit.
    ``direction`` selects the cause or the effect side's transition probabilities.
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
    """Return a product of nonnegative arrays, multiplied by a power of two.

    By default its largest entry is at least 0.5 and less than 1. The product can then be
    normalized even if all its entries would be too small for a float. A product that is
    0 everywhere stays 0.

    Parameters
    ----------
    shape : tuple of int
        The shape of the product.
    factors : sequence of numpy.ndarray
        The arrays, which can be broadcast to ``shape``.
    max_exponent : int, optional
        The binary exponent of the largest entry. A larger exponent keeps small entries
        from becoming 0 if they are to be added up first.

    Returns
    -------
    numpy.ndarray
        The product times ``2**(max_exponent - e)``, where ``e`` is the binary exponent
        of its largest entry.

    Notes
    -----
    The mantissas are multiplied and the exponents are added as integers, so the only
    rounding is that of the mantissas. Adding logarithms instead would lose more accuracy
    the smaller the product is.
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
    """Return the product of some probabilities, which is 0 only if one of them is.

    Parameters
    ----------
    probabilities : list of float
        Probabilities between 0 and 1.

    Returns
    -------
    float
        Their product.

    Raises
    ------
    FloatingPointError
        If every probability is positive but the product is below the smallest
        normal float (about 2.2e-308), where it is 0 or has lost accuracy.

    Notes
    -----
    A product of positive probabilities is the probability of a possible event, however
    improbable. If it were returned as 0, it could not be told from the probability of
    an impossible event, and a measure based on the ratio of two probabilities would
    give 0 where the logarithm of the ratio is finite and can be large.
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
    """Return a unit's cause probabilities before any average could round them to 0.

    The average over background units (Albantakis et al. 2023, Eq. 4) and the average
    over inputs that are cut can both give results too small for a float. This returns
    the mantissas, the exponents, and the units that index them. It returns ``None`` if
    neither average applies, so that the ordinary table has lost nothing.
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
    """Return whether dividing the probabilities by their sum gives accurate values.

    It does if the sum is at least 1, because the entries then only become smaller. If
    it is less, an entry of the result could come from a probability that had lost
    accuracy, or had been rounded to 0, before the division.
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
    """Return the cause repertoire for probabilities too small to multiply as floats."""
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
    """Return each state's product of probabilities, as a mantissa and an exponent."""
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
    """Sum over some inputs, where an average could round the least float to 0.

    The number of states summed over is the same for every state of the purview, so it
    cancels when the repertoire is normalized.
    """
    for axis in axes:
        array = _unit_ops.sum_input(array, axis)
    return array


def _cause_input_sums(
    cs: _CauseInputs, mechanism: tuple[int, ...], purview_set: frozenset[int]
) -> list[_Probabilities]:
    """Sum each mechanism unit's probabilities over its inputs outside the purview."""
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
    """Return one entry of the cause repertoire, as a mantissa and a binary exponent.

    It is accurate even when it is too small to be represented as a float.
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
    """Return the cause repertoire of a mechanism and purview that are not empty.

    It is the normalized product of one factor per mechanism unit.

    Notes
    -----
    The mechanism's state can be possible and yet so improbable, given every state of the
    purview, that the product is too small for a float. The product is then rescaled by
    a power of two before it is normalized, so that the repertoire is still correct.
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
    """Return the effect repertoire over a purview that is not empty."""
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
"""The largest substrate, in units, for which there are repertoire arrays.

NumPy arrays can have at most 64 axes. A unit's transition probabilities have one
axis per unit and one more for the unit's own state.
"""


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
    """Return the average of a table over some of its axes, without those axes."""
    if not axes:
        return table
    return _unit_ops.marginalize_out(table, axes).squeeze(axis=axes)


def _extract_compact_from_proper_tpm(
    proper_tpm: Any,
    unit_indices: tuple[int, ...],
    cm: Any,
) -> tuple[dict[int, np.ndarray], dict[int, tuple[int, ...]]]:
    """Return each unit's table and inputs, from a TPM over the system's units only.

    The inputs are given by their indices in the substrate.
    """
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
    """Return the system units' effect and cause probabilities, as tables over inputs.

    These tables have no axes for units that are not inputs, so they exist for substrates
    of any size. Connections that the system's partition cuts are averaged out.

    Parameters
    ----------
    cs : System
        The system.

    Returns
    -------
    tuple or None
        ``(effect_tables, effect_inputs, cause_tables, cause_inputs)``. For each
        unit, the tables have one axis per input unit and a last axis for the unit's
        own state, and the inputs are the units that those axes stand for. ``None``
        if ``cs`` is of another class, such as a system of macro units.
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
    """Return the system units' transition probabilities, if equal in both directions.

    They are the same if the system is not partitioned and either has no background
    units or holds them in their current states for causes as well
    (``"CONDITION_CURRENT_STATE"``).

    Parameters
    ----------
    cs : System
        The system.

    Returns
    -------
    tuple or None
        ``(tables, inputs)``, as for :func:`compact_directional_unit_factors`, or
        ``None`` if the two directions differ.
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
    """Return a unit's distribution with some inputs held and the others averaged."""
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
    """Return a mechanism's forward, cause and unconstrained forward cause repertoires.

    They are the same as :func:`forward_cause_repertoire`, :func:`cause_repertoire` and
    :func:`unconstrained_forward_cause_repertoire`, but have axes for the purview's units
    only. They therefore exist for substrates with more than 63 units.

    Parameters
    ----------
    cs : System
        The system.
    mechanism, purview : tuple of int
        The indices of the units.

    Returns
    -------
    tuple of numpy.ndarray
        The three repertoires, each with one axis per purview unit, in ascending
        order.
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
    """Return the effect repertoire, with axes for purview units only.

    See :func:`effect_repertoire` and :func:`compact_cause_repertoire_bundle`.
    """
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
    """Return the cause or effect repertoire, with axes for purview units only.

    See :func:`repertoire` and :func:`compact_cause_repertoire_bundle`.
    """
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
    """Return the unconstrained effect repertoire, with axes for purview units only.

    See :func:`unconstrained_forward_effect_repertoire`.
    """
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
    """Raise the error for a substrate with too many units for repertoire arrays."""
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
    """Return the cause repertoire, the probability of each previous purview state.

    The cause repertoire π_c(z | m) is conditional on the mechanism's current state. It
    follows by Bayes' rule from the probability of that state given each purview state
    (:func:`forward_cause_repertoire`), with every purview state equally probable
    beforehand (Albantakis et al. 2023, Eq. 33).
    :meth:`System.cause_repertoire <pyphi.system.System.cause_repertoire>` calls this
    function.

    Parameters
    ----------
    cs : System
        The system, whose current state gives the mechanism's state.
    mechanism, purview : tuple of int
        The indices of the units.

    Returns
    -------
    numpy.ndarray
        The distribution, with one axis per unit of the substrate. Axes of units
        outside the purview have size 1. It is uniform for an empty mechanism, and
        ``array([1.0])`` for an empty purview. It is all zeros if no purview state can
        lead to the mechanism's state.

    Raises
    ------
    ValueError
        If the substrate has more than 63 units, or the repertoire more than
        :data:`MAX_FORWARD_ARRAY_ENTRIES` entries.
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
    """Return the effect repertoire, the probability of each next purview state.

    The effect repertoire π_e(z | m) is conditional on the mechanism's current state.
    Purview units are independent given that state, so it is the product of one
    distribution per purview unit, with the unit's inputs outside the mechanism averaged
    out (Albantakis et al. 2023, Eq. 29).
    :meth:`System.effect_repertoire <pyphi.system.System.effect_repertoire>` calls this
    function.

    Parameters
    ----------
    cs : System
        The system.
    mechanism, purview : tuple of int
        The indices of the units.
    mechanism_state : tuple of int, optional
        The state of each mechanism unit. ``None`` uses the system's current state.
    direction : Direction, optional
        Which transition probabilities to use. ``CAUSE`` uses those for causes, in
        which the background units are averaged over instead of held in their current
        states.

    Returns
    -------
    numpy.ndarray
        The distribution, with one axis per unit of the substrate. Axes of units
        outside the purview have size 1. It is ``array([1.0])`` for an empty purview.

    Raises
    ------
    ValueError
        If ``mechanism_state`` has the wrong length, the substrate has more than 63
        units, or the repertoire has more than :data:`MAX_FORWARD_ARRAY_ENTRIES`
        entries.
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
    """Return the cause or effect repertoire of a mechanism over a purview.

    Parameters
    ----------
    cs : System
        The system.
    direction : Direction
        ``CAUSE`` for :func:`cause_repertoire` or ``EFFECT`` for
        :func:`effect_repertoire`.
    mechanism, purview : tuple of int
        The indices of the units.
    **kwargs
        Further arguments for :func:`effect_repertoire`.

    Returns
    -------
    numpy.ndarray
        The repertoire.
    """
    if direction == Direction.CAUSE:
        return cause_repertoire(cs, mechanism, purview, **kwargs)
    if direction == Direction.EFFECT:
        return effect_repertoire(cs, mechanism, purview, **kwargs)
    _validate.direction(direction)
    raise AssertionError("unreachable")


def unconstrained_repertoire(
    cs: Any, direction: Direction, purview: tuple[int, ...]
) -> Any:
    """Return the cause or effect repertoire of an empty mechanism.

    Parameters
    ----------
    cs : System
        The system.
    direction : Direction
        ``CAUSE`` or ``EFFECT``.
    purview : tuple of int
        The indices of the units.

    Returns
    -------
    numpy.ndarray
        The repertoire. See :func:`unconstrained_cause_repertoire` and
        :func:`unconstrained_effect_repertoire`.
    """
    return repertoire(cs, direction, (), purview)


def unconstrained_cause_repertoire(cs: Any, purview: tuple[int, ...]) -> Any:
    """Return the cause repertoire of an empty mechanism, a uniform distribution.

    Parameters
    ----------
    cs : System
        The system.
    purview : tuple of int
        The indices of the units.

    Returns
    -------
    numpy.ndarray
        The distribution, laid out as for :func:`cause_repertoire`.
    """
    return cause_repertoire(cs, (), purview)


def unconstrained_effect_repertoire(cs: Any, purview: tuple[int, ...]) -> Any:
    """Return the effect repertoire of an empty mechanism.

    It is the product of the purview units' distributions, each averaged over all states
    of the unit's inputs. It is not uniform in general.

    Parameters
    ----------
    cs : System
        The system.
    purview : tuple of int
        The indices of the units.

    Returns
    -------
    numpy.ndarray
        The distribution, laid out as for :func:`effect_repertoire`.
    """
    return effect_repertoire(cs, (), purview)


def expand_repertoire(
    cs: Any,
    direction: Direction,
    repertoire_array: Any,
    *,
    new_purview: tuple[int, ...] | None = None,
) -> Any:
    """Return a repertoire extended to a larger purview.

    The repertoire is multiplied by the unconstrained repertoire of the added units, so
    these are independent of the original ones.

    Parameters
    ----------
    cs : System
        The system.
    direction : Direction
        ``CAUSE`` or ``EFFECT``, the kind of repertoire.
    repertoire_array : numpy.ndarray or None
        The repertoire. ``None`` gives ``None``.
    new_purview : tuple of int, optional
        The larger purview. ``None`` uses all units of the system.

    Returns
    -------
    numpy.ndarray or None
        The distribution over ``new_purview``.

    Raises
    ------
    ValueError
        If ``new_purview`` does not contain the original purview.
    """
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
    """Return a cause repertoire extended to a larger purview.

    See :func:`expand_repertoire`.
    """
    return expand_repertoire(
        cs, Direction.CAUSE, repertoire_array, new_purview=new_purview
    )


def expand_effect_repertoire(
    cs: Any, repertoire_array: Any, *, new_purview: tuple[int, ...] | None = None
) -> Any:
    """Return an effect repertoire extended to a larger purview.

    See :func:`expand_repertoire`.
    """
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
    """Return the repertoire when a partition cuts the mechanism and purview into parts.

    The units in each part of the purview depend only on the mechanism units in the same
    part, so the result is the product of the parts' own repertoires.

    Parameters
    ----------
    cs : System
        The system.
    direction : Direction
        ``CAUSE`` or ``EFFECT``.
    partition : iterable of Part
        The parts, each with a ``mechanism`` and a ``purview``.
    mechanism_measure : callable
        The measure that the result is for, which determines what is returned.
    **kwargs
        ``state``, the purview state, is required for composite measures.
        ``mechanism_state`` replaces the mechanism's current state.

    Returns
    -------
    float or numpy.ndarray
        For a composite measure, as in IIT 4.0, the product of the parts' forward
        probabilities for the purview state ``state``. For any other measure, the
        distribution over all purview states.

    Raises
    ------
    ValueError
        If a composite measure is given without a ``state``.
    FloatingPointError
        If the probability for a composite measure is positive but too small to be
        accurate as a float.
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
    """Return the probability of a mechanism's state given each previous purview state.

    This is the forward cause repertoire p_c(m | z). It is the product of one probability
    per mechanism unit, with the unit's inputs outside the purview averaged out
    (Albantakis et al. 2023, Eq. 30). Normalized over the purview states, it is the cause
    repertoire.

    Parameters
    ----------
    cs : System
        The system.
    mechanism, purview : tuple of int
        The indices of the units.
    purview_state : tuple of int, optional
        A single purview state to evaluate. All other entries of the result are then
        ``NaN``.
    mechanism_state : tuple of int, optional
        The state of each mechanism unit. ``None`` uses the system's current state.

    Returns
    -------
    numpy.ndarray
        The probabilities, with one axis per unit of the substrate. Axes of units
        outside the purview have size 1. In general they do not sum to 1.

    Raises
    ------
    ValueError
        If ``mechanism_state`` has the wrong length, the substrate has more than 63
        units, or the array would have more than :data:`MAX_FORWARD_ARRAY_ENTRIES`
        entries.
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
    """Return the cached calculation of :func:`forward_cause_repertoire`."""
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
    """Return the probability of one unit's state, given each state of the purview.

    The unit's inputs outside the purview are averaged out.
    """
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
    """Return the forward effect repertoire, which is the effect repertoire.

    See :func:`effect_repertoire`.
    """
    return effect_repertoire(cs, mechanism, purview, **kwargs)


def forward_repertoire(
    cs: Any,
    direction: Direction,
    mechanism: tuple[int, ...],
    purview: tuple[int, ...],
    purview_state: tuple[int, ...] | None = None,
    **kwargs: Any,
) -> Any:
    """Return the forward cause or effect repertoire of a mechanism over a purview.

    Parameters
    ----------
    cs : System
        The system.
    direction : Direction
        ``CAUSE`` for :func:`forward_cause_repertoire` or ``EFFECT`` for
        :func:`forward_effect_repertoire`.
    mechanism, purview : tuple of int
        The indices of the units.
    purview_state : tuple of int, optional
        For ``CAUSE``, a single purview state to evaluate. It is ignored for
        ``EFFECT``.
    **kwargs
        Further arguments for the function of that direction.

    Returns
    -------
    numpy.ndarray
        The probabilities.
    """
    if direction == Direction.CAUSE:
        return forward_cause_repertoire(cs, mechanism, purview, purview_state, **kwargs)
    if direction == Direction.EFFECT:
        return forward_effect_repertoire(cs, mechanism, purview, **kwargs)
    _validate.direction(direction)
    raise AssertionError("unreachable")


_MAX_FORWARD_SWEEP_STATES = 2**18
"""The most mechanism states over which an effect repertoire is averaged state by state.

:func:`unconstrained_forward_effect_repertoire` does this only if averaging over one
unit at a time would need an array with more than :data:`MAX_FORWARD_ARRAY_ENTRIES`
entries. With more states than this, it raises an error, because it would take too long.
"""

_MAX_FORWARD_ARRAY_ENTRIES = 2**24
MAX_FORWARD_ARRAY_ENTRIES = _MAX_FORWARD_ARRAY_ENTRIES
"""The largest number of entries in a repertoire or in an intermediate table.

At eight bytes per entry, this is 128 MiB. The probability of a single state does not
need such an array.
"""


def _validate_sweep_size(states: int, what: str, over: tuple[int, ...]) -> None:
    """Raise an error if there are too many states to go through one by one."""
    if states > _MAX_FORWARD_SWEEP_STATES:
        raise ValueError(
            f"{what} over {over} is infeasible at this size: it walks "
            f"{states:,} states, each requiring a full forward repertoire "
            f"(limit {_MAX_FORWARD_SWEEP_STATES:,})"
        )


def _validate_array_size(entries: int, what: str, over: tuple[int, ...]) -> None:
    """Raise an error if a calculation needs too large an array."""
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
    """Average a unit's effect probabilities over all inputs but ``kept_inputs``.

    Returns the table as a factor: the array, its variables and their sizes.
    """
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
    """Return the effect repertoire averaged over all states of the mechanism.

    Every state of the mechanism has equal weight (Albantakis et al. 2023, Eq. 31). It is
    the probability that intrinsic information compares the effect repertoire with. It
    differs from :func:`unconstrained_effect_repertoire` in general, because averaging
    over the mechanism's states together keeps the dependence between purview units that
    share an input.

    Parameters
    ----------
    cs : System
        The system.
    mechanism, purview : tuple of int
        The indices of the units.

    Returns
    -------
    numpy.ndarray
        The distribution, laid out as for :func:`effect_repertoire`.

    Raises
    ------
    ValueError
        If the repertoire is too large, or if the purview units share so many inputs
        that the average cannot be computed one unit at a time and there are too many
        mechanism states to go through.

    Notes
    -----
    Each purview unit depends only on its own inputs, so the average is over a product of
    small tables. It is computed by averaging out one mechanism unit at a time, each time
    the unit whose tables have the smallest product (variable elimination). The largest
    of these products determines the cost. In a ring of 10 binary units, each with itself
    and its two neighbors as inputs, it has 2¹⁴ entries if the mechanism and the purview
    are the whole ring. Going through the mechanism's states would take 2¹⁰ repertoires
    of 2¹⁰ entries each.

    The rounding error grows with the number of mechanism units, not of states. The
    result is not cached.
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
    """Return the product of some factors, with their axes matched by variable.

    Parameters
    ----------
    factors : sequence of tuple
        The factors, each an array and the variables of its axes.
    sizes : dict
        The number of states of each variable.

    Returns
    -------
    tuple
        The product, as a factor. Its variables are in order of first appearance.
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
    """Average a product of factors over one variable.

    The factors that depend on ``variable`` are replaced by the average of their product.
    The others are returned as they are.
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
    """Return an order for averaging out few variables within a size limit, if any.

    This tries every order. The variables that remain determine the size of the next
    table whatever the order so far, so each set of remaining variables is tried only
    once.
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
    """Return an order for averaging out variables, and the total size of its tables.

    Returns ``None`` if no order was found that keeps each table within ``max_entries``.
    """

    binary = all(k == 2 for k in sizes.values())

    def entries(variables: set[Any]) -> int:
        """Return the size of a table, or a number above the limit if it is too large."""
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
        """Return the variable that keeps the next two tables smallest."""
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
    """Return an order for averaging out variables that keeps each table within a limit.

    Parameters
    ----------
    scopes : sequence of tuple
        The variables of each factor. Purview variables ``("z", j)`` are never
        averaged out.
    sizes : dict
        The number of states of each variable.
    max_entries : int
        The largest number of entries in a product of tables.
    eliminate : frozenset, optional
        The mechanism variables ``("m", i)`` to average out. ``None`` means all of
        them.

    Returns
    -------
    list or None
        The variables in order, or ``None`` if no order was found.

    Notes
    -----
    Each step takes the variable whose tables have the smallest product, and the lowest
    index among equals. If that fails when all variables are to be averaged out, a second
    attempt looks two steps ahead: it minimizes the larger of the next two products, then
    the number of pairs of variables that come into a common table for the first time,
    then the second product. If this also fails and
    there are at most 12 variables, all orders are tried. For more variables an order can
    exist even if none is found.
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
    """Return the total size of the tables for averaging out all mechanism variables.

    Parameters
    ----------
    scopes : sequence of tuple
        The variables of each factor.
    sizes : dict
        The number of states of each variable.
    max_entries : int, optional
        The largest number of entries in one table.

    Returns
    -------
    int or None
        The number of entries, or ``None`` if no order was found that keeps every
        table within ``max_entries``.
    """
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
    """Divide the purview's factors into halves that share few mechanism variables.

    Returns the two halves and the variables that they share.
    """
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
    """Average over mechanism states, computing the halves of the purview separately.

    In each half, the mechanism variables that the other does not depend on are averaged
    out. A matrix product then averages over the shared ones. Returns ``None`` if a table
    would have more than ``max_entries`` entries.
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
    """Return the average of a product of factors over all of its variables.

    Parameters
    ----------
    factors : sequence of tuple
        The factors, each an array and its ``("m", i)`` variables.
    sizes : dict
        The number of states of each variable.
    max_entries : int, optional
        The largest number of entries in an intermediate table.

    Returns
    -------
    float or None
        The average, or ``None`` if it needs a larger table.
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
    """Return the sum of some factors, with their axes matched by variable."""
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
    """Return the natural logarithm of a product of factors summed over all variables.

    The factors are given by their logarithms, so that very small products are not lost.

    Parameters
    ----------
    log_factors : sequence of tuple
        The factors, each an array of natural logarithms and its ``("m", i)``
        variables. A probability of 0 is ``-inf``.
    sizes : dict
        The number of states of each variable, including those that no factor
        depends on.
    max_entries : int, optional
        The largest number of entries in an intermediate table.

    Returns
    -------
    float or None
        The logarithm of the sum, or ``None`` if it needs a larger table.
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
    """Return the two most probable states under a normalized product of factors.

    Parameters
    ----------
    factors : sequence of tuple
        The factors, each with its ``("m", i)`` variables. A factor is an array of
        nonnegative numbers, or a pair of arrays with their mantissas and exponents
        (:obj:`numpy.frexp`).
    sizes : dict
        The number of states of each variable, including those that no factor
        depends on.
    at : dict, optional
        A state of all variables to evaluate, instead of searching for the most
        probable ones.
    max_entries : int, optional
        The largest number of entries in an intermediate table.

    Returns
    -------
    tuple or None
        The natural logarithms of the two largest probabilities, a state that has the
        first, and the logarithm of the product's sum. With ``at``, the first value is
        the logarithm of that state's probability and the second is ``-inf``. If the
        product is 0 everywhere, all three logarithms are ``-inf``. ``None`` if a
        larger table is needed.

    Notes
    -----
    Summing out a variable leaves a factor for the other variables. Dividing by this
    sum gives the variable's distribution conditional on them, and the product of these
    conditional distributions is the normalized product. Logarithms are taken only
    after each division, which preserves small differences between probable states even
    when the unnormalized products are tiny.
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
        """Sum out a variable and return the logarithms of its conditional distribution.

        With ``at``, only the logarithm for that state is returned.
        """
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
    """Return the two largest values of a product of factors, and where the first is.

    Parameters
    ----------
    log_factors : sequence of tuple
        The factors, each an array of natural logarithms and its ``("m", i)``
        variables. A probability of 0 is ``-inf``.
    sizes : dict
        The number of states of each variable, including those that no factor
        depends on.
    max_entries : int, optional
        The largest number of entries in an intermediate table.

    Returns
    -------
    tuple or None
        ``(largest, second, state)``. The first two are logarithms, equal if two
        states tie, and ``state`` gives the state of every variable. ``None`` if a
        larger table is needed.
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
    """Return the two largest values of a product, for a given order of the variables.

    With ``conditional``, each variable's table is computed when it is needed instead of
    all at once. It can depend only on that variable and later ones in ``order``.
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
    """Return how many entries apart neighbors along each axis are, in C order."""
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
    """Return the average over mechanism states, going through the states in batches.

    The purview is divided into two halves. For each batch of states, one matrix product
    multiplies the two halves' probabilities and adds up the results, so the memory
    needed does not depend on the number of states.

    Raises
    ------
    ValueError
        If the mechanism has more than :data:`_MAX_FORWARD_SWEEP_STATES` states.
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
    """Return the forward cause probability averaged over all states of the purview.

    Every purview state has equal weight (Albantakis et al. 2023, Eq. 32). It is the
    probability that intrinsic information compares the forward cause repertoire with.
    The result is not cached.

    Parameters
    ----------
    cs : System
        The system.
    mechanism, purview : tuple of int
        The indices of the units.

    Returns
    -------
    numpy.ndarray
        An array laid out as for :func:`forward_cause_repertoire`, with the same
        average as every entry.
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
    """Return the unconstrained forward cause or effect repertoire.

    Parameters
    ----------
    cs : System
        The system.
    direction : Direction
        ``CAUSE`` for :func:`unconstrained_forward_cause_repertoire` or ``EFFECT``
        for :func:`unconstrained_forward_effect_repertoire`.
    mechanism, purview : tuple of int
        The indices of the units.

    Returns
    -------
    numpy.ndarray
        The probabilities.
    """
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
    """Return each purview unit's distribution, given a mechanism's state."""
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
    """Return the probability of one next purview state given the mechanism's state.

    This is one entry of :func:`effect_repertoire`, computed without the rest.

    Parameters
    ----------
    cs : System
        The system.
    mechanism, purview : tuple of int
        The indices of the units.
    purview_state : tuple of int
        The next state of each purview unit.
    mechanism_state : tuple of int, optional
        The state of each mechanism unit. ``None`` uses the system's current state.
    direction : Direction, optional
        Which transition probabilities to use, as for :func:`effect_repertoire`.

    Returns
    -------
    float
        The probability, which is 1 for an empty purview.
    """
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
    """Return the probability of the mechanism's state given one previous purview state.

    This is one entry of :func:`forward_cause_repertoire`, computed without the rest.

    Parameters
    ----------
    cs : System
        The system.
    mechanism, purview : tuple of int
        The indices of the units.
    purview_state : tuple of int
        The previous state of each purview unit.
    mechanism_state : tuple of int, optional
        The state of each mechanism unit. ``None`` uses the system's current state.

    Returns
    -------
    float
        The probability.
    """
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
    """Return the forward cause or effect probability for one state of the purview.

    Parameters
    ----------
    cs : System
        The system.
    direction : Direction
        ``CAUSE`` for :func:`forward_cause_probability` or ``EFFECT`` for
        :func:`forward_effect_probability`.
    mechanism, purview : tuple of int
        The indices of the units.
    purview_state : tuple of int
        The state of each purview unit.
    **kwargs
        Further arguments for the function of that direction.

    Returns
    -------
    float
        The probability.
    """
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
    """Return whether a forward probability is positive before any rounding."""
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
    """Raise the error for a positive probability that is too small for a float."""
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
    """Return a forward probability, or raise an error if it is too small for a float.

    Parameters
    ----------
    cs : System
        The system.
    direction : Direction
        ``CAUSE`` or ``EFFECT``.
    mechanism, purview : tuple of int
        The indices of the units.
    purview_state : tuple of int
        The state of each purview unit.

    Returns
    -------
    float
        The probability. It is 0 only if the state is impossible.

    Raises
    ------
    FloatingPointError
        If the probability is positive but below the smallest normal float.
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
    """Return the cause information of a mechanism over a purview, in IIT 3.0.

    It is the difference between the cause repertoire and the unconstrained one (Oizumi
    et al. 2014, Eq. 1). :meth:`System.cause_info <pyphi.system.System.cause_info>` calls
    this function with the configured measure.

    Parameters
    ----------
    cs : System
        The system.
    mechanism, purview : tuple of int
        The indices of the units.
    **kwargs
        ``repertoire_distance``, the measure of the difference, is required. See
        :func:`pyphi.measures.distribution.repertoire_distance`.

    Returns
    -------
    float
        The cause information.
    """
    return _repertoire_distance(
        cause_repertoire(cs, mechanism, purview),
        unconstrained_cause_repertoire(cs, purview),
        direction=Direction.CAUSE,
        **kwargs,
    )


def effect_info(
    cs: Any, mechanism: tuple[int, ...], purview: tuple[int, ...], **kwargs: Any
) -> float:
    """Return the effect information of a mechanism over a purview, in IIT 3.0.

    It is the difference between the effect repertoire and the unconstrained one (Oizumi
    et al. 2014, Eq. 2). See :func:`cause_info` for the parameters.
    """
    return _repertoire_distance(
        effect_repertoire(cs, mechanism, purview),
        unconstrained_effect_repertoire(cs, purview),
        direction=Direction.EFFECT,
        **kwargs,
    )


def cause_effect_info(
    cs: Any, mechanism: tuple[int, ...], purview: tuple[int, ...], **kwargs: Any
) -> float:
    """Return the lesser of the cause and effect information, in IIT 3.0.

    See Oizumi et al. (2014), Eq. 3, and :func:`cause_info` for the parameters.
    """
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
    """Return the value of a composite measure for every purview state.

    If the cause probabilities are too small for a float, their ratios are taken from the
    cause repertoire instead, which keeps them.
    """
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
    """Return the specified state of a purview, from repertoires that are already known.

    Parameters
    ----------
    direction : Direction
        ``CAUSE`` or ``EFFECT``.
    purview : tuple of int
        The indices of the units.
    selectivity_repertoire : numpy.ndarray
        The cause or effect repertoire.
    forward_repertoire : numpy.ndarray
        The forward repertoire of the same direction.
    unconstrained_repertoire : numpy.ndarray
        The unconstrained forward repertoire of the same direction.
    specification_measure : callable
        The composite measure to maximize.

    Returns
    -------
    StateSpecification
        The specified state, as for :func:`intrinsic_specification`.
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
    """The states of a purview with the largest value, and the next largest value.

    Attributes
    ----------
    shape : tuple of int
        The number of states of each purview unit.
    indices : numpy.ndarray
        The numbers of the tied states, in little-endian order.
    scores : numpy.ndarray
        Their values.
    runner_index : int or None
        The number of the state with the largest value apart from the first tied state.
    runner_information : float or None
        Its value.
    """

    shape: tuple[int, ...]
    indices: np.ndarray
    scores: np.ndarray
    runner_index: int | None
    runner_information: float | None


def _state_maxima(dist: np.ndarray) -> _StateMaxima:
    """Find the states with the largest value, and the next largest value."""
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
    """Return the specified state and its ties, from their numbers and values."""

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
    """Return the purview state that a mechanism specifies.

    This is the state for which the mechanism's state makes the most difference, as
    measured by ``specification_measure`` (Mayner et al. 2026, Eq. 12).
    :meth:`System.intrinsic_specification <pyphi.system.System.intrinsic_specification>`
    calls this function.

    Parameters
    ----------
    cs : System
        The system.
    direction : Direction
        ``CAUSE`` or ``EFFECT``.
    mechanism, purview : tuple of int
        The indices of the units.
    specification_measure : callable
        The measure to maximize. A composite measure, as in IIT 4.0, compares the
        forward repertoire with the unconstrained forward repertoire. Any other
        measure compares the repertoire with the unconstrained one.
    states : iterable of tuple of int, optional
        The purview states to consider. ``None`` considers all of them.

    Returns
    -------
    StateSpecification
        The specified state and its intrinsic specification. If several states have the
        largest value to within ``config.numerics.precision``, this is the first of them
        in little-endian order, and ``ties`` holds them all.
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
    """Return the specified state, linked to all states that are tied with it."""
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
"""Potential purviews, cached for all systems with the same connectivity and units.

They do not depend on the system's state or transition probabilities.
"""


def _effective_cm(cs: Any) -> Any:
    """Return the connections of a system that its transition probabilities need."""
    cm = getattr(cs, "_effective_cm", None)
    return cs.cm if cm is None else cm


def _cm_fingerprint_bytes(cs: Any, cm: Any) -> bytes:
    """Return a hash of the connections ``cm`` and the units of a system."""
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
    """Return the units that a mechanism has connections to or from.

    No other unit can be in a purview over which the mechanism is irreducible.

    Parameters
    ----------
    cm : numpy.ndarray
        The connectivity matrix.
    direction : Direction
        ``CAUSE`` for units with a connection to the mechanism, or ``EFFECT`` for units
        with a connection from it.
    mechanism : tuple of int
        The indices of the mechanism's units.
    units : tuple of int
        The units to consider.

    Returns
    -------
    tuple of int
        Those of ``units`` that are connected to at least one mechanism unit.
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
    """Return the candidates for the purview of a mechanism's cause or effect.

    A purview is left out if its connections with the mechanism split into separate
    blocks (:func:`pyphi.connectivity.block_reducible`). It can't be the best. Either φ
    is zero, or a purview unit has no connection with the mechanism, and φ is at least
    as large without this unit.

    :meth:`System.potential_purviews <pyphi.system.System.potential_purviews>` calls this
    function.

    Parameters
    ----------
    cs : System
        The system. Connections cut by its partition do not count.
    direction : Direction
        ``CAUSE`` or ``EFFECT``.
    mechanism : tuple of int
        The indices of the mechanism's units.
    purviews : iterable of tuple of int, optional
        Consider only these purviews. Those with units outside the system are left
        out.
    max_order : int, optional
        Consider only purviews of at most this many units.
    purview_indices : tuple of int, optional
        Consider only purviews of these units.

    Returns
    -------
    tuple of tuple of int
        The purviews, ordered by size and then by unit indices.

    Notes
    -----
    The order matters when several purviews are tied for the largest φ, because the first
    one is reported: the smallest and, among those of equal size, the first by unit
    indices.

    If the option ``config.infrastructure.cache_potential_purviews`` is set, the result
    is cached for all systems with the same connectivity and units, unless ``purviews``
    is given.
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
    """Return the distinction of an empty mechanism, with φ = 0.

    Its cause and effect have empty purviews. In IIT 3.0, it is the point in concept
    space for the unconstrained repertoires.
    :attr:`System.null_distinction <pyphi.system.System.null_distinction>` calls this
    function.

    Parameters
    ----------
    cs : System
        The system.

    Returns
    -------
    Distinction
        The null distinction.
    """
    cause_rep = cause_repertoire(cs, (), ())
    effect_rep = effect_repertoire(cs, (), ())
    cause = MaximallyIrreducibleCause(_null_ria(Direction.CAUSE, (), (), cause_rep))
    effect = MaximallyIrreducibleEffect(_null_ria(Direction.EFFECT, (), (), effect_rep))
    return Distinction(mechanism=(), cause=cause, effect=effect)


def indices2units(cs: Any, indices: tuple[int, ...]) -> Any:
    """Return the units of a system that have the given indices.

    Parameters
    ----------
    cs : System
        The system.
    indices : tuple of int
        The indices of the units in the substrate.

    Returns
    -------
    tuple of UnitState
        The units with their states, in the same order.

    Raises
    ------
    ValueError
        If an index is not that of a unit of the system.
    """
    if set(indices) - set(cs.unit_indices):
        raise ValueError("`indices` must be a subset of the System's indices.")
    by_index = {unit.index: unit for unit in cs.units}
    return tuple(by_index[n] for n in indices)
