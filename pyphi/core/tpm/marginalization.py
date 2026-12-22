# pyright: strict
"""Causal marginalization — named operations against IIT 4.0 Eq. 3 / Eq. 4."""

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
"""Per-letter Eq. 4 likelihoods that lose precision when stored in binary64.

Each pair holds the mantissas and exponents before final rounding. The
axes are the in-system parents in ascending order. Only rare likelihoods
need this extra representation. The marginal itself stays in [0, 1].
"""


class CauseMarginals:
    """Cause factors for a set of output units — IIT 4.0 Eq. 4.

    Maps each output unit ``i`` to its cause factor of shape
    ``(*alphabet_sizes, k_i)`` in the substrate-global axis convention
    (size-1 input axes mark non-dependence, exactly as in
    :class:`~pyphi.core.tpm.factored.FactoredTPM` factors, and
    ``.factor(i)`` mirrors that class's accessor). Holds only the
    requested output units.
    """

    __slots__ = ("_factors",)

    def __init__(self, factors: Mapping[int, NDArray[np.float64]]) -> None:
        self._factors = dict(factors)

    @property
    def indices(self) -> tuple[int, ...]:
        """The output-unit indices, ascending."""
        return tuple(sorted(self._factors))

    def factor(self, i: int) -> NDArray[np.float64]:
        """The cause factor for output unit ``i``."""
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
    if size > _MAX_INTERMEDIATE_ELEMENTS:
        raise exceptions.IntractableCauseInversionError(
            f"cause inversion would materialize an intermediate of {size} "
            f"elements (cap: {_MAX_INTERMEDIATE_ELEMENTS}); the substrate's "
            f"coupling is too dense for the reduced inversion"
        )


def _merged_elements(shapes: list[tuple[int, ...]]) -> int:
    """Element count of the broadcast product of arrays with these shapes."""
    size = 1
    for k in range(len(shapes[0])):
        size *= max(s[k] for s in shapes)
    return size


_INT64_MIN = int(np.iinfo(np.int64).min)
_UNDERFLOW_SHIFT = -1080


def _frexp_from_array(
    arr: NDArray[np.float64],
) -> tuple[NDArray[np.float64], NDArray[np.int64]]:
    """Split a non-negative array into ``(mantissa, int64 exponent)``."""
    m, e = np.frexp(np.asarray(arr, dtype=np.float64))
    return np.asarray(m, dtype=np.float64), np.asarray(e, dtype=np.int64)


def _frexp_mul(
    m1: NDArray[np.float64],
    e1: NDArray[np.int64],
    m2: NDArray[np.float64],
    e2: NDArray[np.int64],
) -> tuple[NDArray[np.float64], NDArray[np.int64]]:
    """Multiply two ``(mantissa, exponent)`` arrays without underflow."""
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
    """Sum a non-negative ``(mantissa, exponent)`` array along ``axis``.

    Masks zero mantissas before finding each reduction slice's maximum exponent
    (including all-zero slices), shifts each slice relative to its own maximum,
    and re-normalizes the summed mantissa into ``(sum_m, sum_e)``.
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
    """Sum all entries of a non-negative ``(mantissa, exponent)`` array."""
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
    """Round small Eq. 4 entries on the same binary law as a micro-unit.

    The full observation is already known to have positive likelihood.
    Independent components cancel in the posterior normalization. Use
    compact parent labels so this works above NumPy's dimension limit.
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
    """Include exact subnormal products that never raised an underflow."""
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
    """Normalize an exponent-tracked cause factor and recheck small entries."""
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
    """Per-cell ``(mantissa, exponent)`` greedy elimination without normalization."""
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
    """Marginal of ``∏ slices`` over ``keep_axes`` by greedy elimination.

    All arrays are full-ndim with size-1 axes marking non-dependence, so
    ufunc broadcasting aligns factors with no explicit axis bookkeeping
    (valid up to numpy's 64-dimension limit; ``np.einsum`` and
    ``np.broadcast_shapes`` have lower caps and cannot be used here). Each
    step eliminates the axis whose merged product of involved slices is
    smallest, ties breaking toward the lowest axis index — deterministic
    given shapes.

    Runs in plain float64 (bit-identical to dense elimination); callers run
    under ``np.errstate(under="raise")`` and fall back to
    :func:`_sum_product_frexp_raw` on ``FloatingPointError``.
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
    """Exponent-tracked ``(mantissa, exponent)`` Eq. 4 fallback delaying division.

    Preserves Boolean support on the stored input factors across arbitrary
    intermediate products and sums. Binary probabilities near the
    subnormal range can then use the compact integer calculation.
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
    """Cause factors for the system units — IIT 4.0 Eq. 4.

    For each system unit ``i`` and output value ``s_i``:

        factor_i(s_t)[s_i] = Σ_{w_t} P(s_i | s_t, w_t) · (pr_bg(s_t, w_t) / norm)

    where ``pr_bg`` is the joint likelihood of the observed state summed
    over the system past, ``norm`` sums it over all past states, and the
    outer sum runs over background past states. Evaluated as a sum-product
    contraction over the factored TPM's dependence structure: the joint
    likelihood is never materialized over all substrate units, and the
    background weight carries real extent only on background axes some
    system factor depends on. Factors are returned only for output units
    in ``unit_indices``.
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
    """Validate and return ``(shape, sorted_vars)`` for a kept-variable array."""
    out_vars = tuple(sorted(keep_vars))
    shape = tuple(int(alphabet_sizes[v]) for v in out_vars)
    _check_intermediate(math.prod(shape))
    return shape, out_vars


def _align_and_multiply_compact(
    factors: list[tuple[NDArray[np.float64], tuple[int, ...]]],
    alphabet_sizes: tuple[int, ...],
) -> tuple[NDArray[np.float64], tuple[int, ...]]:
    """Multiply compact ``(array, var_indices)`` factors without full-ndim padding."""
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
    """Multiply aligned compact ``(mantissa, exponent, var_indices)`` factors."""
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
    """Per-cell ``(mantissa, exponent)`` compact greedy elimination without scaling."""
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
    """Marginal of ``∏ factors`` over ``keep_vars`` via compact greedy elimination.

    Rescales each intermediate product by its maximum so multiplying factors
    across hundreds of units never underflows float64 (the positive scalar
    cancels identically in ``weight = pr_bg / pr_bg.sum()``). Callers run
    under ``np.errstate(under="raise")`` and fall back to
    :func:`_compact_sum_product_frexp_raw` on ``FloatingPointError``.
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
    """Exponent-tracked ``(mantissa, exponent)`` compact Eq. 4 fallback.

    Delays normalization until the final division, preserving Boolean support
    on the stored input factors. The binary retry also uses compact
    factors and keeps the observed and forward rows consistent.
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
    """Compact cause factors for ``unit_indices`` without NumPy's 64-axis cap.

    Computes the exact IIT 4.0 Eq. 4 background-marginalized cause factor for
    each unit ``i`` in ``unit_indices`` directly over compact parent-only
    arrays, returning ``(tables, inputs)`` where ``tables[i]`` has shape
    ``(*(alphabet[p] for p in inputs[i]), alphabet[i])`` and ``inputs[i]``
    contains only system parents in ascending unit order.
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
    """Cause factors for the system units — IIT 4.0 Eq. 4.

    Returns a :class:`CauseMarginals` mapping each unit in ``unit_indices``
    to its cause factor of shape ``(*alphabet_sizes, k_i)`` in the
    substrate-global axis convention: ``P(s_i,t | s_{M,t+1} = state_M)``
    per output unit, with background units marginalized under
    ``pr_bg / norm`` weighting. Joint/array inputs are converted to
    :class:`~pyphi.core.tpm.factored.FactoredTPM` first.

    Raises
    ------
    pyphi.exceptions.IntractableCauseInversionError
        If an intermediate contraction exceeds the size limit or a
        binary posterior near the subnormal range cannot be resolved
        within the integer budget.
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
    """Cause factors with background units conditioned at their observed
    state — the PyPhi 1.x convention.

    Each output unit ``i`` in ``unit_indices`` gets the forward factor
    ``P(s_i,t+1 | s_t)`` with the background input axes fixed at
    ``background`` (kept as size-1 dims), in the same
    ``(*alphabet_sizes, k_i)`` substrate-global axis convention as
    :func:`cause_marginal`. Equivalent to IIT 4.0 Eq. 4 evaluated on the
    background-conditioned TPM, where the background weight is identically
    1. Bayesian inversion and normalization happen downstream in the
    repertoire algebra, exactly as for the marginalized factors.
    """
    if not isinstance(tpm, FactoredTPM):
        tpm = FactoredTPM.from_joint(tpm.to_array())
    conditioned = tpm.condition(dict(background))
    return CauseMarginals({i: conditioned.factor(i) for i in unit_indices})


def effect_marginal(
    tpm: TPM,
    background: Mapping[int, int],
) -> TPM:
    """Forward TPM conditioned on external state — IIT 4.0 Eq. 3."""
    if isinstance(tpm, FactoredTPM):
        return _effect_marginal_factored(tpm, background)
    return tpm.condition(background)


def _effect_marginal_factored(
    factored: FactoredTPM,
    background: Mapping[int, int],
) -> FactoredTPM:
    """Condition a factored TPM on background nodes."""
    return factored.condition(background)
