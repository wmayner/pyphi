"""Sums and maxima of products of tables, one variable at a time.

A product over many units has too many joint states to list. If each of its factors
depends on a few variables only, the variables can be summed over one after the other
(variable elimination). The order determines how large the intermediate tables get.

A product is given as a list of *factors*. A factor is an array paired with the
variables that its axes stand for: ``("m", i)`` for the state of unit ``i``, which can be
summed over, and ``("z", j)`` for that of unit ``j``, which is kept.
"""

from __future__ import annotations

import math
from collections.abc import Callable
from collections.abc import Sequence
from typing import Any

import numpy as np
from numpy.typing import NDArray

# The largest number of entries in an intermediate table (128 MiB of floats).
MAX_TABLE_ENTRIES = 2**24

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
    max_entries: int = MAX_TABLE_ENTRIES,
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
    max_entries: int = MAX_TABLE_ENTRIES,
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
    max_entries: int = MAX_TABLE_ENTRIES,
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
            index = tuple(int(at[v]) for v in scope)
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
