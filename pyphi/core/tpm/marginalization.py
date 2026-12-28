# pyright: strict
"""A system's transition probabilities with its background units accounted for.

The units of a substrate outside a candidate system are its background. They
contribute nothing to the system's cause-effect power, so their influence is
removed from the transition probabilities first:

- For effects, :func:`effect_marginal` holds the background units in their
  current states (Albantakis et al. 2023, Eq. 3).
- For causes, :func:`cause_marginal` averages over the previous states of the
  background units, weighted by their probability given the current state of the
  whole substrate (Eq. 4). :func:`cause_conditioned` instead holds them in given
  states, the convention used for IIT 3.0.

All of these are forward probabilities, of a unit's state given the preceding
state. The backward probabilities of a cause repertoire follow from them by
Bayes' rule (:func:`pyphi.core.repertoire_algebra.cause_repertoire`).
"""

from __future__ import annotations

import math
from collections.abc import Mapping

import numpy as np
from numpy.typing import NDArray

from pyphi import exceptions

from . import _dyadic
from ._support import require_predecessor
from .base import TPM
from .factored import FactoredTPM
from .factored import sum_axes_pairwise

# Cap on any single intermediate array in the sum-product contraction
# (~1 GiB of float64). Densely coupled substrates whose cheapest elimination
# step exceeds this fail fast with an informative error instead of OOM.
_MAX_INTERMEDIATE_ELEMENTS = 2**27


type _CauseTails = dict[tuple[int, int], tuple[NDArray[np.float64], NDArray[np.int64]]]
"""Probabilities from Eq. 4 that are too small to be stored accurately as floats.

The keys are a unit and one of its states. Each value holds the mantissas and
the exponents of the probabilities before the final rounding, with one axis per
parent of the unit in the system, in ascending order.
"""


class CauseMarginals:
    """Each system unit's transition probabilities given the system's previous state.

    :attr:`System.cause_marginal <pyphi.system.System.cause_marginal>` returns one.
    ``factor(i)[(*s, v)]`` is the probability that unit ``i`` is in state ``v``
    when the previous state was ``s``, with the background units accounted for
    as in :func:`cause_marginal` or :func:`cause_conditioned`. Only the system's
    units have a factor.
    """

    __slots__ = ("_factors",)

    def __init__(self, factors: Mapping[int, NDArray[np.float64]]) -> None:
        self._factors = dict(factors)

    @property
    def indices(self) -> tuple[int, ...]:
        """The units of the system, in ascending order."""
        return tuple(sorted(self._factors))

    def factor(self, i: int) -> NDArray[np.float64]:
        """Return unit ``i``'s probabilities given the previous state of the system.

        Parameters
        ----------
        i : int
            The index of the unit, one of :attr:`indices`.

        Returns
        -------
        numpy.ndarray
            An array with one axis per unit of the substrate, for its previous
            state, and a last axis for unit ``i``'s own state. The axes of the
            background units, and of units that unit ``i`` does not depend on, have
            size 1.
        """
        return self._factors[i]

    def __eq__(self, other: object) -> bool:
        if not isinstance(other, CauseMarginals):
            return NotImplemented
        return self._factors.keys() == other._factors.keys() and all(
            np.array_equal(self._factors[i], other._factors[i]) for i in self._factors
        )

    def __hash__(self) -> int:
        return hash(
            tuple(
                (i, self._factors[i].shape, (self._factors[i] + 0.0).tobytes())
                for i in sorted(self._factors)
            )
        )


def _check_intermediate(size: int) -> None:
    """Raise an error if a table would have too many entries."""
    if size > _MAX_INTERMEDIATE_ELEMENTS:
        raise exceptions.IntractableCauseInversionError(
            f"cause inversion would materialize an intermediate of {size} "
            f"elements (cap: {_MAX_INTERMEDIATE_ELEMENTS}); the substrate's "
            f"coupling is too dense for the reduced inversion"
        )


def _merged_elements(shapes: list[tuple[int, ...]]) -> int:
    """Return the number of entries in the product of arrays with these shapes."""
    size = 1
    for k in range(len(shapes[0])):
        size *= max(s[k] for s in shapes)
    return size


_INT64_MIN = int(np.iinfo(np.int64).min)
_UNDERFLOW_SHIFT = -1080


def _frexp_from_array(
    arr: NDArray[np.float64],
) -> tuple[NDArray[np.float64], NDArray[np.int64]]:
    """Return a nonnegative array as an array of mantissas and one of exponents."""
    m, e = np.frexp(np.asarray(arr, dtype=np.float64))
    return np.asarray(m, dtype=np.float64), np.asarray(e, dtype=np.int64)


def _frexp_mul(
    m1: NDArray[np.float64],
    e1: NDArray[np.int64],
    m2: NDArray[np.float64],
    e2: NDArray[np.int64],
) -> tuple[NDArray[np.float64], NDArray[np.int64]]:
    """Multiply two arrays that are given as mantissas and exponents."""
    m, carry = np.frexp(m1 * m2)
    e = np.where(m > 0.0, e1 + e2 + carry, 0)
    return np.asarray(m, dtype=np.float64), np.asarray(e, dtype=np.int64)


def _frexp_sum(
    m: NDArray[np.float64],
    e: NDArray[np.int64],
    axis: int | tuple[int, ...],
    *,
    keepdims: bool = False,
) -> tuple[NDArray[np.float64], NDArray[np.int64]]:
    """Sum an array that is given as mantissas and exponents over some axes.

    The entries that are added together are first scaled by the largest of them, so that
    the sum is correct even if they are all too small for a float.
    """
    if isinstance(axis, tuple) and not axis:
        return m, e
    pos = m > 0.0
    # Reuse the masked exponents for the shifts. A zero mantissa stays
    # zero at any shift, even on a slice with no positive entries.
    shift = np.where(pos, e, _INT64_MIN)
    peak = np.max(shift, axis=axis, keepdims=True)
    np.subtract(shift, peak, out=shift, where=pos)
    np.maximum(shift, _UNDERFLOW_SHIFT, out=shift)
    # ldexp can use its vectorized loop with 32-bit exponents. All
    # shifts now lie between the underflow threshold and zero.
    offsets = shift.astype(np.int32)
    del pos, shift  # Release both full-size arrays before aligning mantissas.
    with np.errstate(under="ignore"):
        aligned = np.ldexp(m, offsets)
    total_m = np.sum(aligned, axis=axis, keepdims=True)
    sum_m, carry = np.frexp(total_m)
    sum_e = np.where(sum_m > 0.0, peak + carry, 0)
    if not keepdims:
        sum_m = np.squeeze(sum_m, axis=axis)
        sum_e = np.squeeze(sum_e, axis=axis)
    return np.asarray(sum_m, dtype=np.float64), np.asarray(sum_e, dtype=np.int64)


def _frexp_sum_all(m: NDArray[np.float64], e: NDArray[np.int64]) -> tuple[float, int]:
    """Return the sum of all entries of an array of mantissas and exponents."""
    pos = m > 0.0
    if not pos.any():
        return 0.0, 0
    peak = int(e[pos].max())
    shift = np.where(pos, np.maximum(e - peak, _UNDERFLOW_SHIFT), 0).astype(np.int32)
    with np.errstate(under="ignore"):
        total = float(np.sum(np.where(pos, np.ldexp(m, shift), 0.0)))
    sm, carry = math.frexp(total)
    return sm, peak + carry


def _replay_binary_cause(
    factored: FactoredTPM,
    state: tuple[int, ...],
    system: tuple[int, ...],
    unit: int,
    result: NDArray[np.float64],
    mask: NDArray[np.bool_],
) -> None:
    """Recompute small cause probabilities of a binary unit with exact integers.

    These are entries of :func:`_cause_marginal_factored`. The current state must be
    known to have a positive probability. Only the units that are connected to the unit's
    background inputs are used (:func:`~pyphi.core.tpm._dyadic.connected_outputs`),
    because the others cancel when the weights are normalized. No array has an axis for
    every unit, so there can be more units than an array can have axes.
    """
    parents = factored.parents(unit)
    keep = tuple(i for i in parents if i not in system)
    stored = factored.compact_factor(unit)
    direct = stored[tuple(slice(None) if i in system else slice(0, 1) for i in parents)]
    if not keep or np.array_equal(stored, np.broadcast_to(direct, stored.shape)):
        # A constant exterior contributes its own stored row, just as
        # when the redundant parents are omitted from the factor.
        result[mask] = direct.reshape(result.shape)[mask]
        return
    forward = _dyadic.normalized_binary(stored, unit)

    outputs = _dyadic.connected_outputs(
        (factored.parents(i) for i in range(factored.n_units)), keep
    )
    factors: list[_dyadic.Factor] = [
        (
            factored.parents(i),
            _dyadic.binary(
                _dyadic.normalized_binary(factored.compact_factor(i), i), state[i]
            ),
        )
        for i in outputs
    ]
    if _dyadic.fits((), forward.size):
        posterior = _dyadic.sum_product(factors, keep)
        if posterior is not None:
            weights, _ = posterior
            numerators, scale = _dyadic.integers(_dyadic.binary(forward))
            shape = (*(2 if p in keep else 1 for p in parents), 1)
            axes = tuple(i for i, p in enumerate(parents) if p in keep)
            total = (numerators * weights.reshape(shape)).sum(axis=axes)
            _dyadic.replace(result, mask, total, scale * int(weights.sum()))
            return
    _dyadic.average_cells(factors, keep, parents, forward, result, mask)


def _check_binary_rounding(
    factored: FactoredTPM,
    state: tuple[int, ...],
    system: tuple[int, ...],
    unit: int,
    result: NDArray[np.float64],
) -> None:
    """Recompute the smallest probabilities exactly.

    As floats they can lose accuracy without NumPy reporting an underflow.
    """
    mask = (result > 0) & (result < 2.0**-1021)
    if np.any(mask) and all(a == 2 for a in factored.alphabet_sizes):
        _replay_binary_cause(factored, state, system, unit, result, mask)


def _divide_cause_frexp(
    num_m: NDArray[np.float64],
    num_e: NDArray[np.int64],
    den_m: float,
    den_e: int,
    factored: FactoredTPM,
    state: tuple[int, ...],
    system: tuple[int, ...],
    unit: int,
    tails: _CauseTails | None,
) -> NDArray[np.float64]:
    """Return a unit's cause probabilities as floats, given their unnormalized values.

    The probabilities near the smallest float are computed again with exact integers if
    this is possible. If ``tails`` is given, it receives the mantissas and exponents of
    the output states for which a probability is too small to be accurate as a float.
    """
    pos = num_m > 0.0
    if not pos.any():
        return np.zeros(num_m.shape, dtype=np.float64)
    q_m, carry = np.frexp(np.where(pos, num_m / den_m, 0.0))
    q_e = np.where(pos, num_e - den_e + carry, 0)
    if tails is not None and np.any(q_e <= -1022):
        # A subnormal cell (or a positive cell rounded to zero) can
        # determine a posterior or a ratio. Keep the entire letter so
        # that every comparison uses the same normalization.
        for value in range(q_m.shape[-1]):
            if np.any(q_e[..., value] <= -1022):
                tails[unit, value] = (
                    q_m[..., value].squeeze().copy(),
                    q_e[..., value].squeeze().copy(),
                )
    shift = np.where(pos, np.maximum(q_e, _UNDERFLOW_SHIFT), 0).astype(np.int32)
    with np.errstate(under="ignore"):
        result = np.asarray(np.where(pos, np.ldexp(q_m, shift), 0.0), dtype=np.float64)

    # The mantissa is in [1/2, 1). For binary units match the macro
    # screen from a quarter of one quantum through the first normal
    # exponent. Other alphabets retry near zero on small tables.
    alphabet = factored.alphabet_sizes
    if all(a == 2 for a in alphabet):
        near = (q_e >= -1075) & (q_e <= -1021)
        if np.any(near):
            _replay_binary_cause(factored, state, system, unit, result, near)
    elif _dyadic.fits(alphabet, alphabet[unit]):
        near = (q_e == -1075) | (q_e == -1074)
        if np.any(near):
            weights = _dyadic.background_weights(
                (factored.factor(i)[..., s] for i, s in enumerate(state)),
                alphabet,
                system,
            )
            forward, scale = _dyadic.integers(factored.factor(unit))
            background = tuple(i for i in range(factored.n_units) if i not in system)
            total = (forward * weights[..., np.newaxis]).sum(
                axis=background, keepdims=True
            )
            _dyadic.replace(result, near, total, scale * int(weights.sum()))
    return result


def _sum_product_frexp_raw(
    slices: list[NDArray[np.float64]],
    keep_axes: frozenset[int],
) -> tuple[NDArray[np.float64], NDArray[np.int64]]:
    """Compute :func:`_sum_product` with a separate exponent for each entry."""
    factors = [_frexp_from_array(s) for s in slices]
    n = factors[0][0].ndim
    remaining = [k for k in range(n) if k not in keep_axes]
    while remaining:
        best_axis = -1
        best_size = -1
        for k in remaining:
            shapes = [m.shape for m, _ in factors if m.shape[k] > 1]
            size = _merged_elements(shapes) if shapes else 0
            if best_size < 0 or size < best_size:
                best_axis, best_size = k, size
        _check_intermediate(best_size)
        remaining.remove(best_axis)
        involved = [f for f in factors if f[0].shape[best_axis] > 1]
        rest = [f for f in factors if f[0].shape[best_axis] == 1]
        if involved:
            pm, pe = involved[0]
            for fm, fe in involved[1:]:
                pm, pe = _frexp_mul(pm, pe, fm, fe)
            rest.append(_frexp_sum(pm, pe, axis=best_axis, keepdims=True))
        factors = rest
    _check_intermediate(_merged_elements([m.shape for m, _ in factors]))
    om, oe = factors[0]
    for fm, fe in factors[1:]:
        om, oe = _frexp_mul(om, oe, fm, fe)
    return om, oe


def _sum_product(
    slices: list[NDArray[np.float64]],
    keep_axes: frozenset[int],
) -> NDArray[np.float64]:
    """Multiply arrays and sum the product over all axes except ``keep_axes``.

    All arrays have the same number of axes. An axis of size 1 means that the array does
    not depend on that variable. The axes are summed over one at a time, each time the
    one for which the product of the arrays that depend on it is smallest, or the first
    of these. ``np.einsum`` is not used because it allows fewer axes than an array can
    have.

    Callers make NumPy raise ``FloatingPointError`` on underflow, and then use
    :func:`_sum_product_frexp_raw` instead.
    """
    factors = list(slices)
    n = factors[0].ndim
    remaining = [k for k in range(n) if k not in keep_axes]
    while remaining:
        best_axis = -1
        best_size = -1
        for k in remaining:
            shapes = [f.shape for f in factors if f.shape[k] > 1]
            size = _merged_elements(shapes) if shapes else 0
            if best_size < 0 or size < best_size:
                best_axis, best_size = k, size
        _check_intermediate(best_size)
        remaining.remove(best_axis)
        involved = [f for f in factors if f.shape[best_axis] > 1]
        rest = [f for f in factors if f.shape[best_axis] == 1]
        if involved:
            prod = involved[0]
            for f in involved[1:]:
                prod = prod * f
            rest.append(prod.sum(axis=best_axis, keepdims=True))
        factors = rest
    _check_intermediate(_merged_elements([f.shape for f in factors]))
    out = factors[0]
    for f in factors[1:]:
        out = out * f
    return out


def _cause_marginal_factored_frexp(
    factored: FactoredTPM,
    state: tuple[int, ...],
    unit_indices: tuple[int, ...],
    slices: list[NDArray[np.float64]],
    relevant: frozenset[int],
    background_axes: tuple[int, ...],
    tails: _CauseTails | None,
) -> CauseMarginals:
    """Compute :func:`_cause_marginal_factored` with a separate exponent for each entry.

    This is for probabilities that are too small for a float. The division is delayed to
    the end, so that no product or sum before it is lost to underflow. Binary
    probabilities near the smallest float are then recomputed with exact integers.
    """
    pr_m, pr_e = _sum_product_frexp_raw(slices, keep_axes=relevant)
    norm_m, norm_e = _frexp_sum_all(pr_m, pr_e)
    if norm_m <= 0.0:
        raise exceptions.StateUnreachableBackwardsError(state)

    out_factors: dict[int, NDArray[np.float64]] = {}
    for i in unit_indices:
        forward_i = factored.factor(i)
        _check_intermediate(_merged_elements([forward_i.shape, (*pr_m.shape, 1)]))
        fwd_m, fwd_e = _frexp_from_array(forward_i)
        wm, we = _frexp_mul(fwd_m, fwd_e, pr_m[..., np.newaxis], pr_e[..., np.newaxis])
        if background_axes:
            wm, we = _frexp_sum(wm, we, background_axes, keepdims=True)
        out_factors[i] = _divide_cause_frexp(
            wm, we, norm_m, norm_e, factored, state, unit_indices, i, tails
        )
    return CauseMarginals(out_factors)


def _cause_marginal_factored(
    factored: FactoredTPM,
    state: tuple[int, ...],
    unit_indices: tuple[int, ...],
    *,
    _tails: _CauseTails | None = None,
) -> CauseMarginals:
    """Return each system unit's cause factor (Albantakis et al. 2023, Eq. 4).

    For a unit ``i``, a previous state ``s`` of the system and a state ``v`` of the
    unit::

        factor_i[s, v] = Σ_w P(s_i = v | s, w) · weight(w) / Σ_w weight(w)

    where ``w`` runs over the previous states of the background units and
    ``weight(w)`` is the probability of the observed current state of the
    substrate, summed over the previous states of the system. The weight is
    computed by eliminating one unit at a time, so no array over every unit of the
    substrate is needed, and it has an axis only for the background units that some
    system unit depends on.
    """
    n = factored.n_units
    system = frozenset(unit_indices)
    background_axes = tuple(k for k in range(n) if k not in system)

    # An unused background contributes a scalar that cancels exactly.
    # It still needs positive mass under the full observation.
    relevant = frozenset(
        p for i in unit_indices for p in factored.parents(i) if p not in system
    )
    if not relevant:
        require_predecessor(factored, state)
        return CauseMarginals({i: factored.factor(i).copy() for i in unit_indices})

    slices = [factored.factor(j)[..., state[j]] for j in range(n)]
    try:
        with np.errstate(under="raise"):
            pr_bg = _sum_product(slices, keep_axes=relevant)
            norm = pr_bg.sum()
            if norm <= 0.0:
                raise exceptions.StateUnreachableBackwardsError(state)
            weight = pr_bg / norm

            out_factors: dict[int, NDArray[np.float64]] = {}
            for i in unit_indices:
                forward_i = factored.factor(i)
                _check_intermediate(
                    _merged_elements([forward_i.shape, (*weight.shape, 1)])
                )
                weighted = forward_i * weight[..., np.newaxis]
                if background_axes:
                    weighted = sum_axes_pairwise(
                        weighted, background_axes, keepdims=True
                    )
                _check_binary_rounding(factored, state, unit_indices, i, weighted)
                out_factors[i] = weighted
            return CauseMarginals(out_factors)
    except FloatingPointError:
        return _cause_marginal_factored_frexp(
            factored, state, unit_indices, slices, relevant, background_axes, _tails
        )


def _checked_keep_shape(
    keep_vars: frozenset[int],
    alphabet_sizes: tuple[int, ...],
) -> tuple[tuple[int, ...], tuple[int, ...]]:
    """Return the shape of a table over ``keep_vars``, and these variables in order."""
    out_vars = tuple(sorted(keep_vars))
    shape = tuple(int(alphabet_sizes[v]) for v in out_vars)
    _check_intermediate(math.prod(shape))
    return shape, out_vars


def _align_and_multiply_compact(
    factors: list[tuple[NDArray[np.float64], tuple[int, ...]]],
    alphabet_sizes: tuple[int, ...],
) -> tuple[NDArray[np.float64], tuple[int, ...]]:
    """Multiply tables that have axes only for the variables that they depend on.

    Returns the product and its variables.
    """
    all_vars = tuple(sorted({v for _, vs in factors for v in vs}))
    shape = tuple(int(alphabet_sizes[v]) for v in all_vars)
    _check_intermediate(math.prod(shape))
    acc: NDArray[np.float64] = np.ones(shape, dtype=np.float64)
    pos = {v: ax for ax, v in enumerate(all_vars)}
    for arr, vs in factors:
        if not vs:
            acc = acc * float(arr)
            continue
        order = tuple(sorted(range(len(vs)), key=lambda i: pos[vs[i]]))
        ordered = np.transpose(arr, order) if order != tuple(range(len(vs))) else arr
        vs_set = frozenset(vs)
        view_shape = tuple(
            int(alphabet_sizes[v]) if v in vs_set else 1 for v in all_vars
        )
        acc = acc * ordered.reshape(view_shape)
    return acc, all_vars


def _align_and_mul_frexp_compact(
    factors: list[tuple[NDArray[np.float64], NDArray[np.int64], tuple[int, ...]]],
    alphabet_sizes: tuple[int, ...],
) -> tuple[NDArray[np.float64], NDArray[np.int64], tuple[int, ...]]:
    """Compute :func:`_align_and_multiply_compact` for mantissas and exponents."""
    all_vars = tuple(sorted({v for _, _, vs in factors for v in vs}))
    shape = tuple(int(alphabet_sizes[v]) for v in all_vars)
    _check_intermediate(math.prod(shape))
    acc_m: NDArray[np.float64] = np.ones(shape, dtype=np.float64)
    acc_e: NDArray[np.int64] = np.zeros(shape, dtype=np.int64)
    pos = {v: ax for ax, v in enumerate(all_vars)}
    for m_arr, e_arr, vs in factors:
        if not vs:
            acc_m, acc_e = _frexp_mul(
                acc_m,
                acc_e,
                np.asarray(float(m_arr), dtype=np.float64),
                np.asarray(int(e_arr), dtype=np.int64),
            )
            continue
        order = tuple(sorted(range(len(vs)), key=lambda i: pos[vs[i]]))
        if order != tuple(range(len(vs))):
            m_ord = np.transpose(m_arr, order)
            e_ord = np.transpose(e_arr, order)
        else:
            m_ord, e_ord = m_arr, e_arr
        vs_set = frozenset(vs)
        view_shape = tuple(
            int(alphabet_sizes[v]) if v in vs_set else 1 for v in all_vars
        )
        acc_m, acc_e = _frexp_mul(
            acc_m, acc_e, m_ord.reshape(view_shape), e_ord.reshape(view_shape)
        )
    return acc_m, acc_e, all_vars


def _compact_sum_product_frexp_raw(
    factors: list[tuple[NDArray[np.float64], tuple[int, ...]]],
    keep_vars: frozenset[int],
    alphabet_sizes: tuple[int, ...],
) -> tuple[NDArray[np.float64], NDArray[np.int64], tuple[int, ...]]:
    """Compute :func:`_compact_sum_product` with a separate exponent for each entry."""
    active: list[tuple[NDArray[np.float64], NDArray[np.int64], tuple[int, ...]]] = []
    for arr, vs in factors:
        peak = float(np.max(arr)) if arr.size else 0.0
        if peak <= 0.0:
            shape, out_vars = _checked_keep_shape(keep_vars, alphabet_sizes)
            return (
                np.zeros(shape, dtype=np.float64),
                np.zeros(shape, dtype=np.int64),
                out_vars,
            )
        if vs:
            fm, fe = _frexp_from_array(arr)
            active.append((fm, fe, vs))

    all_vars = {v for _, _, vs in active for v in vs}
    remaining = sorted(all_vars - keep_vars)
    while remaining:
        best_var = -1
        best_size = -1
        for var in remaining:
            merged: set[int] = set()
            for _, _, vs in active:
                if var in vs:
                    merged.update(vs)
            size = 1
            for v in merged:
                size *= int(alphabet_sizes[v])
            if best_size < 0 or size < best_size:
                best_var, best_size = var, size
        _check_intermediate(best_size)
        remaining.remove(best_var)
        involved = [f for f in active if best_var in f[2]]
        rest = [f for f in active if best_var not in f[2]]
        if involved:
            pm, pe, prod_vars = _align_and_mul_frexp_compact(involved, alphabet_sizes)
            axis = prod_vars.index(best_var)
            sm, se = _frexp_sum(pm, pe, axis=axis, keepdims=False)
            if not np.any(sm > 0.0):
                shape, out_vars = _checked_keep_shape(keep_vars, alphabet_sizes)
                return (
                    np.zeros(shape, dtype=np.float64),
                    np.zeros(shape, dtype=np.int64),
                    out_vars,
                )
            kept_vars = tuple(v for v in prod_vars if v != best_var)
            if kept_vars:
                rest.append((sm, se, kept_vars))
        active = rest

    if not active:
        shape, out_vars = _checked_keep_shape(keep_vars, alphabet_sizes)
        return (
            np.ones(shape, dtype=np.float64),
            np.zeros(shape, dtype=np.int64),
            out_vars,
        )
    om, oe, out_vars = _align_and_mul_frexp_compact(active, alphabet_sizes)
    if frozenset(out_vars) != keep_vars:
        missing = sorted(keep_vars - frozenset(out_vars))
        extras = [
            (
                np.ones(int(alphabet_sizes[v]), dtype=np.float64),
                np.zeros(int(alphabet_sizes[v]), dtype=np.int64),
                (v,),
            )
            for v in missing
        ]
        om, oe, out_vars = _align_and_mul_frexp_compact(
            [(om, oe, out_vars), *extras], alphabet_sizes
        )
    return om, oe, out_vars


def _compact_sum_product(
    factors: list[tuple[NDArray[np.float64], tuple[int, ...]]],
    keep_vars: frozenset[int],
    alphabet_sizes: tuple[int, ...],
) -> tuple[NDArray[np.float64], tuple[int, ...]]:
    """Multiply tables and sum the product over all variables except ``keep_vars``.

    The tables have axes only for the variables that they depend on. Each intermediate
    result is divided by its largest entry, so that a product over hundreds of units does
    not become too small for a float. The result is therefore correct only up to a common
    factor, which cancels when it is normalized.

    Callers make NumPy raise ``FloatingPointError`` on underflow, and then use
    :func:`_compact_sum_product_frexp_raw` instead.
    """
    active: list[tuple[NDArray[np.float64], tuple[int, ...]]] = []
    for arr, vs in factors:
        peak = float(np.max(arr)) if arr.size else 0.0
        if peak <= 0.0:
            shape, out_vars = _checked_keep_shape(keep_vars, alphabet_sizes)
            return np.zeros(shape, dtype=np.float64), out_vars
        if vs:
            active.append((np.asarray(arr, dtype=np.float64) / peak, vs))

    all_vars = {v for _, vs in active for v in vs}
    remaining = sorted(all_vars - keep_vars)
    while remaining:
        best_var = -1
        best_size = -1
        for var in remaining:
            merged: set[int] = set()
            for _, vs in active:
                if var in vs:
                    merged.update(vs)
            size = 1
            for v in merged:
                size *= int(alphabet_sizes[v])
            if best_size < 0 or size < best_size:
                best_var, best_size = var, size
        _check_intermediate(best_size)
        remaining.remove(best_var)
        involved = [f for f in active if best_var in f[1]]
        rest = [f for f in active if best_var not in f[1]]
        if involved:
            prod, prod_vars = _align_and_multiply_compact(involved, alphabet_sizes)
            axis = prod_vars.index(best_var)
            summed = prod.sum(axis=axis)
            peak = float(np.max(summed)) if summed.size else 0.0
            if peak <= 0.0:
                shape, out_vars = _checked_keep_shape(keep_vars, alphabet_sizes)
                return np.zeros(shape, dtype=np.float64), out_vars
            kept_vars = tuple(v for v in prod_vars if v != best_var)
            if kept_vars:
                rest.append((summed / peak, kept_vars))
        active = rest

    if not active:
        shape, out_vars = _checked_keep_shape(keep_vars, alphabet_sizes)
        return np.ones(shape, dtype=np.float64), out_vars
    out, out_vars = _align_and_multiply_compact(active, alphabet_sizes)
    if frozenset(out_vars) != keep_vars:
        missing = sorted(keep_vars - frozenset(out_vars))
        extras = [
            (np.ones(int(alphabet_sizes[v]), dtype=np.float64), (v,)) for v in missing
        ]
        out, out_vars = _align_and_multiply_compact(
            [(out, out_vars), *extras], alphabet_sizes
        )
    return out, out_vars


def _cause_marginal_compact_frexp(
    factored: FactoredTPM,
    state: tuple[int, ...],
    unit_indices: tuple[int, ...],
    slices: list[tuple[NDArray[np.float64], tuple[int, ...]]],
    relevant: frozenset[int],
    tails: _CauseTails | None,
) -> tuple[dict[int, NDArray[np.float64]], dict[int, tuple[int, ...]]]:
    """Compute :func:`cause_marginal_compact` with a separate exponent for each entry.

    This is for probabilities that are too small for a float. The division is delayed to
    the end, so that no product or sum before it is lost.
    """
    alphabet = factored.alphabet_sizes
    system = frozenset(unit_indices)
    pr_m, pr_e, bg_vars = _compact_sum_product_frexp_raw(slices, relevant, alphabet)
    norm_m, norm_e = _frexp_sum_all(pr_m, pr_e)
    if norm_m <= 0.0:
        raise exceptions.StateUnreachableBackwardsError(state)

    tables: dict[int, NDArray[np.float64]] = {}
    inputs: dict[int, tuple[int, ...]] = {}
    for i in unit_indices:
        forward_i = factored.compact_factor(i)
        parents_i = factored.parents(i)
        sys_parents = tuple(p for p in parents_i if p in system)
        bg_parents = tuple(p for p in parents_i if p not in system)
        if not bg_parents:
            tables[i] = np.asarray(forward_i, dtype=np.float64)
            inputs[i] = sys_parents
            continue
        bg_parent_set = frozenset(bg_parents)
        sum_axes = tuple(ax for ax, v in enumerate(bg_vars) if v not in bg_parent_set)
        if sum_axes:
            wm, we = _frexp_sum(pr_m, pr_e, sum_axes, keepdims=False)
        else:
            wm, we = pr_m, pr_e
        w_vars = tuple(v for v in bg_vars if v in bg_parent_set)
        w_pos = {v: ax for ax, v in enumerate(w_vars)}
        if tuple(bg_parents) != w_vars:
            perm = tuple(w_pos[p] for p in bg_parents)
            wm = np.transpose(wm, perm)
            we = np.transpose(we, perm)
        view_shape = (
            *(int(alphabet[p]) if p in bg_parent_set else 1 for p in parents_i),
            1,
        )
        fwd_m, fwd_e = _frexp_from_array(forward_i)
        prod_m, prod_e = _frexp_mul(
            fwd_m, fwd_e, wm.reshape(view_shape), we.reshape(view_shape)
        )
        bg_axes = tuple(ax for ax, p in enumerate(parents_i) if p in bg_parent_set)
        num_m, num_e = _frexp_sum(prod_m, prod_e, bg_axes, keepdims=False)
        tables[i] = _divide_cause_frexp(
            num_m, num_e, norm_m, norm_e, factored, state, unit_indices, i, tails
        )
        inputs[i] = sys_parents
    return tables, inputs


def cause_marginal_compact(
    factored: FactoredTPM,
    state: tuple[int, ...],
    unit_indices: tuple[int, ...],
    *,
    _tails: _CauseTails | None = None,
) -> tuple[dict[int, NDArray[np.float64]], dict[int, tuple[int, ...]]]:
    """Return :func:`cause_marginal`'s probabilities as tables over each unit's parents.

    These tables have no axis for units that a unit does not depend on, so they
    exist for substrates with more units than a NumPy array can have dimensions.

    Parameters
    ----------
    factored : FactoredTPM
        The TPM of the substrate.
    state : tuple of int
        The current state of the whole substrate, one entry per unit.
    unit_indices : tuple of int
        The units of the system. All other units are background.

    Returns
    -------
    tables : dict of int to numpy.ndarray
        For each system unit, its transition probabilities given the previous
        states of its parents in the system: one axis per parent, then an axis
        for the unit's own state.
    parents : dict of int to tuple of int
        For each system unit, the parents that index its table, in ascending
        order.

    Raises
    ------
    pyphi.exceptions.StateUnreachableBackwardsError
        If no previous state of the substrate leads to ``state``.
    pyphi.exceptions.IntractableCauseInversionError
        As for :func:`cause_marginal`.
    """
    n = factored.n_units
    alphabet = factored.alphabet_sizes
    system = frozenset(unit_indices)

    relevant = frozenset(
        p for i in unit_indices for p in factored.parents(i) if p not in system
    )
    if not relevant:
        require_predecessor(factored, state)
        return (
            {i: factored.compact_factor(i) for i in unit_indices},
            {i: factored.parents(i) for i in unit_indices},
        )
    slices: list[tuple[NDArray[np.float64], tuple[int, ...]]] = [
        (factored.compact_factor(j)[..., state[j]], factored.parents(j))
        for j in range(n)
    ]
    try:
        with np.errstate(under="raise"):
            pr_bg, bg_vars = _compact_sum_product(slices, relevant, alphabet)
            norm = float(pr_bg.sum())
            if norm <= 0.0:
                raise exceptions.StateUnreachableBackwardsError(state)
            weight = pr_bg / norm

            tables: dict[int, NDArray[np.float64]] = {}
            inputs: dict[int, tuple[int, ...]] = {}
            for i in unit_indices:
                forward_i = factored.compact_factor(i)
                parents_i = factored.parents(i)
                sys_parents = tuple(p for p in parents_i if p in system)
                bg_parents = tuple(p for p in parents_i if p not in system)
                if not bg_parents:
                    tables[i] = np.asarray(forward_i, dtype=np.float64)
                    inputs[i] = sys_parents
                    continue
                # Marginalize ``weight`` to just the background parents of unit ``i``
                # before multiplying so intermediates never carry unrelated bg axes.
                bg_parent_set = frozenset(bg_parents)
                sum_axes = tuple(
                    ax for ax, v in enumerate(bg_vars) if v not in bg_parent_set
                )
                w_i = sum_axes_pairwise(weight, sum_axes) if sum_axes else weight
                w_vars = tuple(v for v in bg_vars if v in bg_parent_set)
                w_pos = {v: ax for ax, v in enumerate(w_vars)}
                # Align ``w_i`` onto the background axes of ``forward_i``.
                if tuple(bg_parents) != w_vars:
                    perm = tuple(w_pos[p] for p in bg_parents)
                    w_i = np.transpose(w_i, perm)
                view_shape = (
                    *(int(alphabet[p]) if p in bg_parent_set else 1 for p in parents_i),
                    1,
                )
                weighted = forward_i * w_i.reshape(view_shape)
                bg_axes = tuple(
                    ax for ax, p in enumerate(parents_i) if p in bg_parent_set
                )
                tables[i] = sum_axes_pairwise(weighted, bg_axes)
                _check_binary_rounding(factored, state, unit_indices, i, tables[i])
                inputs[i] = sys_parents
            return tables, inputs
    except FloatingPointError:
        return _cause_marginal_compact_frexp(
            factored, state, unit_indices, slices, relevant, _tails
        )


def cause_marginal(
    tpm: TPM,
    state: tuple[int, ...],
    unit_indices: tuple[int, ...],
    *,
    _tails: _CauseTails | None = None,
) -> CauseMarginals:
    """Return each unit's transition probabilities given the system's previous state.

    The previous states of the background units are averaged out, weighted by
    their probability given the current state of the whole substrate, with a
    uniform prior (Albantakis et al. 2023, Eq. 4).

    Parameters
    ----------
    tpm : FactoredTPM or JointTPM
        The TPM of the substrate.
    state : tuple of int
        The current state of the whole substrate, one entry per unit.
    unit_indices : tuple of int
        The units of the system. All other units are background.

    Returns
    -------
    CauseMarginals
        One array per system unit. The product of their entries for the system's
        current state is the probability that a given previous state of the system
        leads to it.

    Raises
    ------
    pyphi.exceptions.StateUnreachableBackwardsError
        If no previous state of the substrate leads to ``state``.
    pyphi.exceptions.IntractableCauseInversionError
        If an intermediate array would be too large because the units are too
        densely connected, or if a probability near the smallest float cannot be
        computed exactly within the limits of the integer calculation.
    """
    if isinstance(tpm, FactoredTPM):
        return _cause_marginal_factored(tpm, state, unit_indices, _tails=_tails)
    factored = FactoredTPM.from_joint(tpm.to_array())
    return cause_marginal(factored, state, unit_indices, _tails=_tails)


def cause_conditioned(
    tpm: TPM,
    unit_indices: tuple[int, ...],
    background: Mapping[int, int],
) -> CauseMarginals:
    """Return each unit's transition probabilities with the background held fixed.

    This replaces :func:`cause_marginal` when
    ``config.formalism.iit.background_conditioning`` is
    ``"CONDITION_CURRENT_STATE"``, the convention of PyPhi 1.x and IIT 3.0. The
    previous states of the background units are taken to be the given ones instead
    of being averaged over.

    Parameters
    ----------
    tpm : FactoredTPM or JointTPM
        The TPM of the substrate.
    unit_indices : tuple of int
        The units of the system.
    background : mapping of int to int
        The background units, each with the state to hold it in.

    Returns
    -------
    CauseMarginals
        One array per system unit, laid out as for :func:`cause_marginal`.
    """
    if not isinstance(tpm, FactoredTPM):
        tpm = FactoredTPM.from_joint(tpm.to_array())
    conditioned = tpm.condition(dict(background))
    return CauseMarginals({i: conditioned.factor(i) for i in unit_indices})


def effect_marginal(
    tpm: TPM,
    background: Mapping[int, int],
) -> TPM:
    """Return the TPM of the substrate with the background held in its current state.

    This gives a system's effect probabilities (Albantakis et al. 2023, Eq. 3).

    Parameters
    ----------
    tpm : FactoredTPM or JointTPM
        The TPM of the substrate.
    background : mapping of int to int
        The background units, each with its current state.

    Returns
    -------
    FactoredTPM or JointTPM
        A TPM over the same units, of the same class as ``tpm``, that no longer
        depends on the background units. It still includes their own next states.
    """
    if isinstance(tpm, FactoredTPM):
        return _effect_marginal_factored(tpm, background)
    return tpm.condition(background)


def _effect_marginal_factored(
    factored: FactoredTPM,
    background: Mapping[int, int],
) -> FactoredTPM:
    """Condition a factored TPM on the background units."""
    return factored.condition(background)
