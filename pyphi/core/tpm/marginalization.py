# pyright: strict
"""Causal marginalization — named operations against IIT 4.0 Eq. 3 / Eq. 4."""

from __future__ import annotations

from collections.abc import Mapping

import numpy as np
from numpy.typing import NDArray

from pyphi import exceptions

from .base import TPM
from .factored import FactoredTPM
from .factored import sum_axes_pairwise

# Cap on any single intermediate array in the sum-product contraction
# (~1 GiB of float64). Densely coupled substrates whose cheapest elimination
# step exceeds this fail fast with an informative error instead of OOM.
_MAX_INTERMEDIATE_ELEMENTS = 2**27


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


def _cause_marginal_factored(
    factored: FactoredTPM,
    state: tuple[int, ...],
    node_indices: tuple[int, ...],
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
    in ``node_indices``.
    """
    n = factored.n_nodes
    system = frozenset(node_indices)
    background_axes = tuple(k for k in range(n) if k not in system)

    # Per-unit likelihood of the observed state given the past, full-ndim
    # with size-1 non-parent axes: factor_j(s_t)[state_j].
    slices = [factored.factor(j)[..., state[j]] for j in range(n)]

    # Background axes some system factor actually depends on — the only
    # axes on which the outputs can see the weight.
    relevant = frozenset(
        k
        for i in node_indices
        for k, dim in enumerate(factored.factor(i).shape[:-1])
        if dim > 1 and k not in system
    )

    pr_bg = _sum_product(slices, keep_axes=relevant)
    norm = pr_bg.sum()
    if norm <= 0.0:
        raise exceptions.StateUnreachableBackwardsError(state)
    weight = pr_bg / norm

    out_factors: dict[int, NDArray[np.float64]] = {}
    for i in node_indices:
        forward_i = factored.factor(i)
        _check_intermediate(_merged_elements([forward_i.shape, (*weight.shape, 1)]))
        weighted = forward_i * weight[..., np.newaxis]
        if background_axes:
            weighted = sum_axes_pairwise(weighted, background_axes, keepdims=True)
        out_factors[i] = weighted
    return CauseMarginals(out_factors)


def _align_and_multiply_compact(
    factors: list[tuple[NDArray[np.float64], tuple[int, ...]]],
    alphabet_sizes: tuple[int, ...],
) -> tuple[NDArray[np.float64], tuple[int, ...]]:
    """Multiply compact ``(array, var_indices)`` factors without full-ndim padding."""
    all_vars = tuple(sorted({v for _, vs in factors for v in vs}))
    shape = tuple(int(alphabet_sizes[v]) for v in all_vars)
    _check_intermediate(int(np.prod(shape)) if shape else 1)
    pos = {v: ax for ax, v in enumerate(all_vars)}
    acc: NDArray[np.float64] = np.ones(shape, dtype=np.float64)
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


def _compact_sum_product(
    factors: list[tuple[NDArray[np.float64], tuple[int, ...]]],
    keep_vars: frozenset[int],
    alphabet_sizes: tuple[int, ...],
) -> tuple[NDArray[np.float64], tuple[int, ...]]:
    """Marginal of ``∏ factors`` over ``keep_vars`` via compact greedy elimination.

    Rescales each intermediate product by its maximum so multiplying factors
    across hundreds of units never underflows float64 (the positive scalar
    cancels identically in ``weight = pr_bg / pr_bg.sum()``).
    """
    active: list[tuple[NDArray[np.float64], tuple[int, ...]]] = []
    for arr, vs in factors:
        peak = float(np.max(arr)) if arr.size else 0.0
        if peak <= 0.0:
            shape = tuple(int(alphabet_sizes[v]) for v in sorted(keep_vars))
            return np.zeros(shape, dtype=np.float64), tuple(sorted(keep_vars))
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
                shape = tuple(int(alphabet_sizes[v]) for v in sorted(keep_vars))
                return np.zeros(shape, dtype=np.float64), tuple(sorted(keep_vars))
            kept_vars = tuple(v for v in prod_vars if v != best_var)
            if kept_vars:
                rest.append((summed / peak, kept_vars))
        active = rest

    if not active:
        shape = tuple(int(alphabet_sizes[v]) for v in sorted(keep_vars))
        return np.ones(shape, dtype=np.float64), tuple(sorted(keep_vars))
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


def cause_marginal_compact(
    factored: FactoredTPM,
    state: tuple[int, ...],
    node_indices: tuple[int, ...],
) -> tuple[dict[int, NDArray[np.float64]], dict[int, tuple[int, ...]]]:
    """Compact cause factors for ``node_indices`` without NumPy's 64-axis cap.

    Computes the exact IIT 4.0 Eq. 4 background-marginalized cause factor for
    each unit ``i`` in ``node_indices`` directly over compact parent-only
    arrays, returning ``(tables, inputs)`` where ``tables[i]`` has shape
    ``(*(alphabet[p] for p in inputs[i]), alphabet[i])`` and ``inputs[i]``
    contains only system parents in ascending unit order.
    """
    n = factored.n_nodes
    alphabet = factored.alphabet_sizes
    system = frozenset(node_indices)

    slices: list[tuple[NDArray[np.float64], tuple[int, ...]]] = [
        (factored.compact_factor(j)[..., state[j]], factored.parents(j))
        for j in range(n)
    ]
    relevant = frozenset(
        p for i in node_indices for p in factored.parents(i) if p not in system
    )
    pr_bg, bg_vars = _compact_sum_product(slices, relevant, alphabet)
    norm = float(pr_bg.sum())
    if norm <= 0.0:
        raise exceptions.StateUnreachableBackwardsError(state)
    weight = pr_bg / norm

    tables: dict[int, NDArray[np.float64]] = {}
    inputs: dict[int, tuple[int, ...]] = {}
    for i in node_indices:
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
        sum_axes = tuple(ax for ax, v in enumerate(bg_vars) if v not in bg_parent_set)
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
        bg_axes = tuple(ax for ax, p in enumerate(parents_i) if p in bg_parent_set)
        tables[i] = sum_axes_pairwise(weighted, bg_axes)
        inputs[i] = sys_parents
    return tables, inputs


def cause_marginal(
    tpm: TPM,
    state: tuple[int, ...],
    node_indices: tuple[int, ...],
) -> CauseMarginals:
    """Cause factors for the system units — IIT 4.0 Eq. 4.

    Returns a :class:`CauseMarginals` mapping each unit in ``node_indices``
    to its cause factor of shape ``(*alphabet_sizes, k_i)`` in the
    substrate-global axis convention: ``P(s_i,t | s_{M,t+1} = state_M)``
    per output unit, with background units marginalized under
    ``pr_bg / norm`` weighting. Joint/array inputs are converted to
    :class:`~pyphi.core.tpm.factored.FactoredTPM` first.
    """
    if isinstance(tpm, FactoredTPM):
        return _cause_marginal_factored(tpm, state, node_indices)
    factored = FactoredTPM.from_joint(tpm.to_array())
    return cause_marginal(factored, state, node_indices)


def cause_conditioned(
    tpm: TPM,
    node_indices: tuple[int, ...],
    background: Mapping[int, int],
) -> CauseMarginals:
    """Cause factors with background units conditioned at their observed
    state — the PyPhi 1.x convention.

    Each output unit ``i`` in ``node_indices`` gets the forward factor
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
    return CauseMarginals({i: conditioned.factor(i) for i in node_indices})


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
