# substrate_generator/__init__.py
"""High-level interface for creating systems by specifying architecture."""

import difflib
import inspect
import string
from collections.abc import Callable
from collections.abc import Iterable
from collections.abc import Mapping
from collections.abc import Sequence
from functools import partial
from numbers import Integral
from typing import Any

import numpy as np
from numpy.typing import NDArray
from scipy.special import expit

from pyphi.labels import UnitLabels
from pyphi.substrate import Substrate
from pyphi.utils import all_states

from . import ising
from . import mechanisms as _mechanisms
from . import unit_functions
from . import utils as _sg_utils
from .mechanism_combinations import MECHANISM_COMBINATIONS
from .mechanism_combinations import composite
from .mechanisms import MECHANISMS
from .mechanisms import STATE_DEPENDENT
from .mechanisms import WEIGHTED
from .mechanisms import input_weight_count

UNIT_FUNCTIONS = {
    "ising": ising.probability,
    "boolean": unit_functions.boolean_function,
    "gaussian": unit_functions.gaussian,
    "naka_rushton": unit_functions.naka_rushton,
    "or": unit_functions.logical_or_function,
    "and": unit_functions.logical_and_function,
    "logical_or": unit_functions.logical_or_function,
    "logical_and": unit_functions.logical_and_function,
    "parity": unit_functions.logical_parity_function,
    "nor": unit_functions.logical_nor_function,
    "nand": unit_functions.logical_nand_function,
    "nparity": unit_functions.logical_nparity_function,
    "and_gate": _mechanisms.and_gate,
    "or_gate": _mechanisms.or_gate,
}

# Register the ported substrate_modeler mechanisms under any name not already
# bound by the weighted-threshold logical gates above (so ``"and"``/``"or"``
# keep their existing meaning in :func:`build_substrate`, while ``"and_gate"``
# and ``"or_gate"`` expose the two-input truth-table gates unambiguously).
UNIT_FUNCTIONS.update(
    {name: func for name, func in MECHANISMS.items() if name not in UNIT_FUNCTIONS}
)

_BUILTIN_UNIT_FUNCS = frozenset(UNIT_FUNCTIONS.values())
_BUILTIN_MECHANISM_FUNCS = frozenset(MECHANISMS.values())
_STATE_DEPENDENT_FUNCS = frozenset(MECHANISMS[name] for name in STATE_DEPENDENT)

__all__ = [
    "MECHANISMS",
    "MECHANISM_COMBINATIONS",
    "UNIT_FUNCTIONS",
    "build_substrate",
    "build_tpm",
    "composite",
    "create_substrate",
    "random_substrate",
]


def _check_unit_function_kwargs(
    unit_functions: str | Callable | Iterable[str | Callable],
    kwargs: Mapping[str, Any],
) -> None:
    """Raise if a keyword names no parameter of any of the unit functions.

    Keywords given to :func:`build_tpm` are passed to every unit function, and
    the unit functions accept extra keywords so that one set of keywords can
    serve a mix of functions. A misspelt keyword would therefore change the
    substrate silently; this check rejects it instead. A callable outside
    :data:`UNIT_FUNCTIONS` that accepts ``**kwargs`` may read any keyword, so
    when one is present the check is skipped.

    Parameters
    ----------
    unit_functions : str or Callable or Iterable[str or Callable]
        The unit functions, as accepted by :func:`build_tpm`.
    kwargs : Mapping[str, Any]
        The keywords that will be passed to every unit function.

    Raises
    ------
    TypeError
        If a keyword is not a named parameter of at least one unit function.
    """
    if not kwargs:
        return
    if isinstance(unit_functions, str) or callable(unit_functions):
        unit_functions = [unit_functions]
    builtin = list(UNIT_FUNCTIONS.values())
    names: set[str] = set()
    for unit_function in unit_functions:
        func = (
            UNIT_FUNCTIONS.get(unit_function, unit_function)
            if isinstance(unit_function, str)
            else unit_function
        )
        try:
            params = list(inspect.signature(func).parameters.values())
        except (TypeError, ValueError):  # not introspectable: accept anything
            return
        if func not in builtin and any(p.kind is p.VAR_KEYWORD for p in params):
            return
        names.update(
            p.name for p in params[3:] if p.kind not in (p.VAR_POSITIONAL, p.VAR_KEYWORD)
        )
    for key in kwargs:
        if key not in names:
            close = difflib.get_close_matches(key, names, n=1)
            hint = f" Did you mean {close[0]!r}?" if close else ""
            raise TypeError(
                f"unexpected keyword argument {key!r}: no unit function takes "
                f"it (they take {sorted(names)}).{hint}"
            )


def _default_labels(n: int) -> UnitLabels:
    """Default labels: ``A..Z`` up to 26 units, else ``u0, u1, ...``."""
    if n <= len(string.ascii_uppercase):
        return UnitLabels(string.ascii_uppercase[:n], range(n))
    return UnitLabels(None, range(n))


def _resolve_unit_functions(
    unit_functions: str | Callable | Iterable[str | Callable],
    n: int,
    kwargs: Mapping[str, Any],
) -> list[Callable]:
    """Validate and resolve ``unit_functions`` to one callable per node."""
    if isinstance(unit_functions, str):
        unit_functions_list: list[str | Callable] = [unit_functions] * n
    elif callable(unit_functions):
        unit_functions_list = [unit_functions] * n
    else:
        unit_functions_list = list(unit_functions)
        if len(unit_functions_list) != n:
            raise ValueError(
                "Number of unit functions must match number of nodes in weight matrix"
            )

    unknown = sorted(
        {f for f in unit_functions_list if isinstance(f, str)} - UNIT_FUNCTIONS.keys()
    )
    if unknown:
        raise ValueError(
            f"unknown unit function(s) {unknown}; the names are "
            f"{sorted(UNIT_FUNCTIONS)}, or pass a callable"
        )
    _check_unit_function_kwargs(unit_functions_list, kwargs)
    return [UNIT_FUNCTIONS[f] if isinstance(f, str) else f for f in unit_functions_list]


def _unwrap_partial(func: Callable) -> tuple[Callable, dict[str, Any]]:
    """Unwrap nested keyword-only ``functools.partial`` wrappers."""
    bound: dict[str, Any] = {}
    curr: Any = func
    while isinstance(curr, partial) and not curr.args:
        if curr.keywords:
            for key, value in curr.keywords.items():
                bound.setdefault(key, value)
        curr = curr.func
    return curr, bound


def _is_local_builtin(func: Callable, element: int, cm: NDArray[np.int_]) -> bool:
    """Whether ``func`` is a built-in unit function reading only ``cm[:, element]``."""
    base, bound = _unwrap_partial(func)
    if base not in _BUILTIN_UNIT_FUNCS:
        return False
    if base in _STATE_DEPENDENT_FUNCS and not cm[element, element]:
        return False
    explicit_inputs = bound.get("inputs")
    if explicit_inputs is not None and any(
        not cm[int(i), element] for i in explicit_inputs
    ):
        return False
    modulation = bound.get("modulation")
    if isinstance(modulation, Mapping):
        for mod in modulation.get("modulator", ()):
            if not cm[int(mod), element]:
                return False
    return True


def _parent_state_grid(d: int) -> NDArray[np.int8]:
    """Return ``(2**d, d)`` binary parent states in C-contiguous ``(2,)*d`` order."""
    if d == 0:
        return np.empty((1, 0), dtype=np.int8)
    shifts = np.arange(d - 1, -1, -1, dtype=np.int64)
    return ((np.arange(1 << d, dtype=np.int64)[:, None] >> shifts) & 1).astype(np.int8)


def _ising_logits(
    w_col: NDArray[np.float64],
    w_p: NDArray[np.float64],
    grid: NDArray[np.int8],
    params: Mapping[str, Any],
) -> NDArray[np.float64]:
    temperature = ising._temperature(
        w_col, params.get("temperature", 1.0), params.get("constant_log_odds", False)
    )
    field = params.get("field", 0.0)
    # All energies share one dyadic scale. Sum exactly so that permuting
    # equal inputs cannot change a later minimum partition.
    from pyphi.core.tpm import _dyadic

    if not len(w_p):
        return np.full(len(grid), -field / temperature)
    coefficients, scale = _dyadic.integers(w_p)
    if sum(map(abs, coefficients)) < 1 << 63:
        coefficients = coefficients.astype(np.int64)
    energy = (2 * grid - 1) @ coefficients
    scaled = (
        np.ldexp(energy.astype(float), 1 - scale.bit_length())
        if energy.dtype != object
        else np.asarray(energy / scale, dtype=float)
    )
    return (scaled - field) / temperature


def _vec_logical(
    base: Callable,
    w_col: NDArray[np.float64],
    w_p: NDArray[np.float64],
    grid: NDArray[np.int8],
) -> NDArray[np.float64]:
    twi = grid.astype(np.float64) @ w_p
    if base in (
        unit_functions.logical_or_function,
        unit_functions.logical_nor_function,
    ):
        res = twi >= 1
        if base is unit_functions.logical_nor_function:
            res = ~res
    elif base in (
        unit_functions.logical_and_function,
        unit_functions.logical_nand_function,
    ):
        res = twi >= int((w_col > 0).sum())
        if base is unit_functions.logical_nand_function:
            res = ~res
    else:
        res = (twi % 2) >= 1
        if base is unit_functions.logical_nparity_function:
            res = ~res
    return res.astype(np.float64)


def _vec_naka_rushton(
    w_p: NDArray[np.float64],
    grid: NDArray[np.int8],
    params: Mapping[str, Any],
) -> NDArray[np.float64]:
    exponent = params.get("exponent", 2.0)
    threshold = params.get("threshold", 1.0)
    twi = grid.astype(np.float64) @ w_p
    if np.any(twi < 0) and not float(exponent).is_integer():
        raise ValueError(
            f"naka_rushton received negative weighted input with non-integer "
            f"exponent {exponent}"
        )
    x = twi**exponent
    denom = x + threshold
    if np.any(denom == 0):
        raise ValueError("naka_rushton denominator x**exponent + threshold is 0")
    return np.asarray(x / denom, dtype=np.float64)


def _vec_gaussian(
    w_p: NDArray[np.float64],
    grid: NDArray[np.int8],
    params: Mapping[str, Any],
) -> NDArray[np.float64]:
    mu = params.get("mu", 0.0)
    sigma = params.get("sigma", 0.5)
    if sigma == 0:
        raise ValueError("sigma must be nonzero")
    x = (2.0 * grid - 1.0) @ w_p
    return np.asarray(np.exp(-0.5 * (((x - mu) / sigma) ** 2)), dtype=np.float64)


def _vec_sigmoid(
    element: int,
    weights: NDArray[Any],
    parent_pos: Mapping[int, int],
    grid: NDArray[np.int8],
    params: Mapping[str, Any],
) -> NDArray[np.float64] | None:
    ins = _mechanisms._ordered_inputs(element, weights, params.get("inputs"))
    if any(i not in parent_pos for i in ins):
        return None
    w = _mechanisms._input_weights(
        "sigmoid", element, weights, ins, params.get("input_weights")
    )
    s = grid[:, [parent_pos[i] for i in ins]].astype(np.float64)
    if params.get("ising", True):
        s = 2.0 * s - 1.0
    y = expit(params.get("determinism", 5.0) * (s @ w - params.get("threshold", 0.0)))
    return np.asarray(
        _sg_utils.map_to_floor_and_ceil(
            y, params.get("floor", 0.0), params.get("ceiling", 1.0)
        ),
        dtype=np.float64,
    )


def _vec_resonator(
    element: int,
    weights: NDArray[Any],
    parent_pos: Mapping[int, int],
    grid: NDArray[np.int8],
    params: Mapping[str, Any],
) -> NDArray[np.float64] | None:
    if (
        "determinism" not in params
        or "threshold" not in params
        or element not in parent_pos
    ):
        return None
    ins = _mechanisms._ordered_inputs(element, weights, params.get("inputs"))
    if any(i not in parent_pos for i in ins):
        return None
    base_w = _mechanisms._input_weights(
        "resonator", element, weights, ins, params.get("input_weights")
    )
    wsm = params.get("weight_scale_mapping")
    if wsm is None:
        wsm = _mechanisms.DEFAULT_WEIGHT_SCALE_MAPPING
    lut = np.array(
        [[wsm[(0, 0)], wsm[(0, 1)]], [wsm[(1, 0)], wsm[(1, 1)]]], dtype=np.float64
    )
    u_state = grid[:, parent_pos[element]]
    i_states = grid[:, [parent_pos[i] for i in ins]]
    scales = lut[u_state[:, None], i_states]
    eff_w = np.where(i_states == u_state[:, None], scales * base_w, -scales * base_w)
    arg = np.sum((2.0 * i_states - 1.0) * eff_w, axis=1)
    y = expit(params["determinism"] * (arg - params["threshold"]))
    return np.asarray(
        _sg_utils.map_to_floor_and_ceil(
            y, params.get("floor", 0.0), params.get("ceiling", 1.0)
        ),
        dtype=np.float64,
    )


def _vec_gate(
    base: Callable,
    element: int,
    weights: NDArray[Any],
    parent_pos: Mapping[int, int],
    grid: NDArray[np.int8],
    params: Mapping[str, Any],
) -> NDArray[np.float64] | None:
    ins = _mechanisms._ordered_inputs(element, weights, params.get("inputs"))
    if any(i not in parent_pos for i in ins):
        return None
    floor = float(params.get("floor", 0.0))
    ceiling = float(params.get("ceiling", 1.0))
    cols = [parent_pos[i] for i in ins]
    if base is _mechanisms.copy_gate:
        _mechanisms._require_input_count("copy", ins, 1)
        out = np.where(grid[:, cols[0]] == 1, ceiling, floor)
    elif base is _mechanisms.and_gate:
        _mechanisms._require_input_count("and", ins, 2)
        out = np.where((grid[:, cols[0]] == 1) & (grid[:, cols[1]] == 1), ceiling, floor)
    elif base is _mechanisms.or_gate:
        _mechanisms._require_input_count("or", ins, 2)
        out = np.where((grid[:, cols[0]] == 0) & (grid[:, cols[1]] == 0), floor, ceiling)
    elif base is _mechanisms.xor_gate:
        _mechanisms._require_input_count("xor", ins, 2)
        out = np.where(grid[:, cols[0]] != grid[:, cols[1]], ceiling, floor)
    elif base is _mechanisms.democracy:
        _mechanisms._require_input_count("democracy", ins, 1, at_least=True)
        out = grid[:, cols].mean(axis=1, dtype=np.float64) * (ceiling - floor) + floor
    else:
        _mechanisms._require_input_count("majority", ins, 1, at_least=True)
        avg = np.rint(grid[:, cols].mean(axis=1, dtype=np.float64))
        out = avg * (ceiling - floor) + floor
    return np.asarray(out, dtype=np.float64)


_LOGICAL_UNIT_FUNCS = frozenset(
    {
        unit_functions.logical_or_function,
        unit_functions.logical_nor_function,
        unit_functions.logical_and_function,
        unit_functions.logical_nand_function,
        unit_functions.logical_parity_function,
        unit_functions.logical_nparity_function,
    }
)

_GATE_UNIT_FUNCS = frozenset(
    {
        _mechanisms.copy_gate,
        _mechanisms.and_gate,
        _mechanisms.or_gate,
        _mechanisms.xor_gate,
        _mechanisms.democracy,
        _mechanisms.majority,
    }
)


def _vectorized_unit_probs(
    func: Callable,
    element: int,
    weights: NDArray[Any],
    parents: tuple[int, ...],
    grid: NDArray[np.int8],
    kwargs: Mapping[str, Any],
) -> NDArray[np.float64] | None:
    """Vectorized batch evaluation of a built-in unit function over ``grid``.

    Returns an array of shape ``(len(grid),)`` giving ``P(next=1)`` for each
    row of ``grid``, or ``None`` if ``func`` should use the scalar path.
    """
    base, bound = _unwrap_partial(func)
    if base not in _BUILTIN_UNIT_FUNCS:
        return None
    params = {**bound, **kwargs}
    w_col = np.asarray(weights[:, element], dtype=np.float64)
    w_p = w_col[list(parents)] if parents else np.empty(0, dtype=np.float64)

    result: NDArray[np.float64] | None = None
    if base is ising.probability:
        result = ising._probabilities(_ising_logits(w_col, w_p, grid, params))[1]
    elif base in _LOGICAL_UNIT_FUNCS:
        result = _vec_logical(base, w_col, w_p, grid)
    elif base is unit_functions.naka_rushton:
        result = _vec_naka_rushton(w_p, grid, params)
    elif base is unit_functions.gaussian:
        result = _vec_gaussian(w_p, grid, params)
    else:
        parent_pos = {p: idx for idx, p in enumerate(parents)}
        if base is _mechanisms.sigmoid:
            result = _vec_sigmoid(element, weights, parent_pos, grid, params)
        elif base is _mechanisms.resonator:
            result = _vec_resonator(element, weights, parent_pos, grid, params)
        elif base in _GATE_UNIT_FUNCS:
            result = _vec_gate(base, element, weights, parent_pos, grid, params)
    return result


def _unit_parent_table(
    unit_func: Callable,
    element: int,
    weights: NDArray[Any],
    parents: tuple[int, ...],
    n: int,
    kwargs: Mapping[str, Any],
) -> NDArray[np.float64]:
    """Compute one unit's ``(2,) * len(parents)`` ON-probability table."""
    d = len(parents)
    grid = _parent_state_grid(d)
    vec = _vectorized_unit_probs(unit_func, element, weights, parents, grid, kwargs)
    if vec is not None:
        return vec.reshape((2,) * d)
    p_on = np.empty((2,) * d, dtype=np.float64)
    state = [0] * n
    parent_states: Iterable[tuple[int, ...]] = all_states(d) if d else ((),)
    for p_state in parent_states:
        for k, p_idx in enumerate(parents):
            state[p_idx] = p_state[k]
        p_on[p_state] = float(unit_func(element, weights, tuple(state), **kwargs))
    return p_on


def _build_factored_tpm(
    resolved_funcs: Sequence[Callable],
    weights: NDArray[Any],
    cm: NDArray[np.int_],
    kwargs: Mapping[str, Any],
) -> Any:
    """Evaluate each unit over only its connected parent states.

    Produces a compact :class:`~pyphi.core.tpm.factored.FactoredTPM` indexed
    only by each unit's parents, avoiding both the ``O(N * 2**N)`` dense TPM
    construction and NumPy's 64-axis limit when ``cm`` is sparse.
    """
    from pyphi.core.tpm.factored import FactoredTPM

    n = len(resolved_funcs)
    tables: list[NDArray[np.float64]] = []
    parents_list: list[tuple[int, ...]] = []
    for element, unit_func in enumerate(resolved_funcs):
        parents = tuple(int(i) for i in np.nonzero(cm[:, element])[0])
        base, bound = _unwrap_partial(unit_func)
        if base is ising.probability:
            w = np.asarray(weights[:, element], dtype=float)
            logits = _ising_logits(
                w,
                w[list(parents)],
                _parent_state_grid(len(parents)),
                {**bound, **kwargs},
            )
            p_off, p_on = ising._probabilities(logits.reshape((2,) * len(parents)))
        else:
            p_on = _unit_parent_table(unit_func, element, weights, parents, n, kwargs)
            p_off = 1.0 - p_on
        tables.append(np.stack((p_off, p_on), axis=-1))
        parents_list.append(parents)
    return FactoredTPM.from_factors(tables, parents_list)


def build_tpm(
    unit_functions: str | Callable | Iterable[str | Callable],
    weights: NDArray[Any],
    **kwargs,
):
    """Build a binary state-by-unit TPM from unit functions and a weight matrix.

    Each unit function is evaluated at every one of the ``2**N`` substrate
    states, returning the probability that its node is ON at the next step.

    Parameters
    ----------
    unit_functions : str or Callable or Iterable[str or Callable]
        A single unit function (a name in :data:`UNIT_FUNCTIONS` or a callable
        with signature ``f(element, weights, state, **kwargs) -> float``)
        applied to every node, or an iterable of ``N`` such functions, one per
        node.
    weights : numpy.ndarray
        Square ``N × N`` connection weight matrix; ``weights[i, j]`` couples
        input ``i`` to node ``j``.
    **kwargs : Any
        Passed through to every unit function. Each keyword must be a named
        parameter of at least one of the unit functions. The keywords are not
        checked when a unit function is a callable outside
        :data:`UNIT_FUNCTIONS` that accepts ``**kwargs``, or one whose
        signature cannot be inspected.

    Returns
    -------
    numpy.ndarray
        A state-by-unit TPM of shape ``(2,) * N + (N,)``; entry
        ``tpm[state + (j,)]`` is the probability that node ``j`` is ON given
        ``state``.

    Raises
    ------
    ValueError
        If ``weights`` is not square, or if an iterable of unit functions does
        not have one entry per node.
    TypeError
        If a keyword argument is not a parameter of any unit function.
    """
    if weights.ndim != 2 or weights.shape[0] != weights.shape[1]:
        raise ValueError("weights must be a square matrix")

    N = weights.shape[0]
    resolved_funcs = _resolve_unit_functions(unit_functions, N, kwargs)
    cm = (weights != 0).astype(int)
    tpm = np.empty([2] * N + [N], dtype=np.float64)
    scalar_elements: list[tuple[int, Callable]] = []
    for element, unit_func in enumerate(resolved_funcs):
        if _is_local_builtin(unit_func, element, cm):
            parents = tuple(int(i) for i in np.nonzero(cm[:, element])[0])
            p_on = _unit_parent_table(unit_func, element, weights, parents, N, kwargs)
            parent_set = set(parents)
            bcast_shape = tuple(2 if j in parent_set else 1 for j in range(N))
            tpm[..., element] = np.broadcast_to(p_on.reshape(bcast_shape), (2,) * N)
        else:
            scalar_elements.append((element, unit_func))
    if scalar_elements:
        for state in all_states(N):
            for element, unit_func in scalar_elements:
                tpm[(*state, element)] = unit_func(element, weights, state, **kwargs)
    return tpm


def build_substrate(
    unit_functions: str | Callable | Iterable[str | Callable],
    weights: NDArray[Any],
    unit_labels: UnitLabels | None = None,
    **kwargs,
):
    """Build a PyPhi substrate from a weight matrix and unit functions.

    The connectivity matrix is derived from the nonzero entries of ``weights``.

    Parameters
    ----------
    unit_functions : str or Callable or Iterable[str or Callable]
        A single unit function applied to every node, or an iterable of one
        function per node. Each function has signature
        ``f(element, weights, state, **kwargs) -> float`` returning a
        probability; a string names an entry in :data:`UNIT_FUNCTIONS`.
    weights : numpy.ndarray
        Square weight matrix describing the substrate's connectivity.
    unit_labels : UnitLabels, optional
        Labels for the nodes. Defaults to ``A, B, C, ...``.
    **kwargs : Any
        Passed through :func:`build_tpm` to every unit function. Each keyword
        must be a named parameter of at least one of the unit functions, with
        the exceptions described there.

    Returns
    -------
    Substrate
        A PyPhi substrate whose TPM is built by :func:`build_tpm` and whose
        connectivity matrix marks the nonzero entries of ``weights``.
    """
    if weights.ndim != 2 or weights.shape[0] != weights.shape[1]:
        raise ValueError("weights must be a square matrix")
    N = weights.shape[0]
    if unit_labels is None:
        unit_labels = _default_labels(N)
    resolved_funcs = _resolve_unit_functions(unit_functions, N, kwargs)
    cm = (weights != 0).astype(int)
    is_sparse = any(int(cm[:, j].sum()) < N for j in range(N))
    all_local = all(_is_local_builtin(f, j, cm) for j, f in enumerate(resolved_funcs))
    if all_local and (
        is_sparse
        or any(_unwrap_partial(f)[0] is ising.probability for f in resolved_funcs)
    ):
        factored = _build_factored_tpm(resolved_funcs, weights, cm, kwargs)
        return Substrate.from_factored(factored, cm=cm, unit_labels=unit_labels)
    tpm = build_tpm(resolved_funcs, weights, **kwargs)
    return Substrate(tpm, cm=cm, unit_labels=unit_labels)


def _sub_specs(spec: Mapping[str, Any]):
    """Yield the simple sub-specs of a node spec (the spec itself if not composite)."""
    if "composite" in spec:
        yield from spec["composite"]
    else:
        yield spec


def _connectivity_indices(spec: Mapping[str, Any]):
    """Yield every unit a node spec reads: its inputs and its modulators.

    A modulator is a connection whether or not it is also listed among the
    ``inputs``.
    """
    for sub in _sub_specs(spec):
        for i in sub["inputs"]:
            yield int(i)
        modulation = sub.get("params", {}).get("modulation") or {}
        for i in modulation.get("modulator", ()):
            yield int(i)


def _is_state_dependent(spec: Mapping[str, Any]) -> bool:
    if "composite" in spec:
        return any(sub["mechanism"] in STATE_DEPENDENT for sub in spec["composite"])
    return spec.get("mechanism") in STATE_DEPENDENT


_SIMPLE_SPEC_KEYS = ("mechanism", "inputs", "params")
_COMPOSITE_SPEC_KEYS = ("composite", "mechanism_combination", "combination_params")


def _reject_unknown(names: Iterable[str], allowed: Iterable[str], what: str) -> None:
    """Raise ``TypeError`` for a name outside ``allowed``, with a close match."""
    allowed = sorted(allowed)
    for name in names:
        if name not in allowed:
            close = difflib.get_close_matches(name, allowed, n=1)
            hint = f" Did you mean {close[0]!r}?" if close else ""
            raise TypeError(
                f"{what} has an unknown key {name!r}; the keys are {allowed}.{hint}"
            )


def _named_options(func: Any, skip: int) -> set[str] | None:
    """The keyword options ``func`` names after its first ``skip`` parameters,
    or ``None`` when a callable outside PyPhi accepts any keyword."""
    params = list(inspect.signature(func).parameters.values())
    builtin = func in MECHANISMS.values() or func in MECHANISM_COMBINATIONS.values()
    if not builtin and any(p.kind is p.VAR_KEYWORD for p in params):
        return None
    return {
        p.name
        for p in params[skip:]
        if p.kind not in (p.VAR_POSITIONAL, p.VAR_KEYWORD) and p.name != "inputs"
    }


def _check_spec(spec: Mapping[str, Any], where: str) -> None:
    """Raise for a node spec that would silently build a different substrate.

    A misspelt key or parameter would otherwise be dropped and the parameter
    left at its default, and ``input_weights`` of the wrong length would be
    paired with the wrong inputs; both change the substrate without warning.

    Raises
    ------
    TypeError
        If the spec has a key or parameter it does not use.
    ValueError
        If a weighted mechanism's ``input_weights`` does not have one weight
        for each input it is paired with.
    """
    if "composite" in spec:
        _reject_unknown(spec, _COMPOSITE_SPEC_KEYS, where)
        combination = spec.get("mechanism_combination", "selective")
        combine = (
            MECHANISM_COMBINATIONS[combination]
            if isinstance(combination, str)
            else combination
        )
        options = _named_options(combine, 1)
        if options is not None:
            _reject_unknown(
                spec.get("combination_params", {}),
                options,
                f"{where}'s combination_params",
            )
        for k, sub in enumerate(spec["composite"]):
            _check_spec(sub, f"{where}'s composite[{k}]")
        return
    _reject_unknown(spec, _SIMPLE_SPEC_KEYS, where)
    mechanism = spec["mechanism"]
    func = MECHANISMS[mechanism] if isinstance(mechanism, str) else mechanism
    options = _named_options(func, 3)
    if options is None:
        return
    if mechanism in WEIGHTED:
        options.add("input_weights")
    params = spec.get("params", {})
    _reject_unknown(params, options, f"{where}'s params")
    input_weights = params.get("input_weights")
    inputs = spec.get("inputs")
    if mechanism in WEIGHTED and input_weights is not None and inputs is not None:
        expected, paired_with = input_weight_count(mechanism, tuple(inputs), params)
        if len(input_weights) != expected:
            raise ValueError(
                f"{where}: {mechanism} has {expected} {paired_with} but "
                f"{len(input_weights)} input_weights"
            )


def _spec_uses_only_builtins(spec: Mapping[str, Any]) -> bool:
    """Return whether every (sub-)mechanism in ``spec`` is a built-in local mechanism."""
    return all(
        (m := sub["mechanism"]) in MECHANISMS or m in _BUILTIN_MECHANISM_FUNCS
        for sub in _sub_specs(spec)
    )


def _unit_function(spec: Mapping[str, Any]) -> Callable:
    """Resolve a node spec to a bound unit function ``f(element, weights, state)``."""
    if "composite" in spec:
        return composite(
            spec["composite"],
            spec.get("mechanism_combination", "selective"),
            **spec.get("combination_params", {}),
        )
    base = MECHANISMS[spec["mechanism"]]
    return partial(base, inputs=tuple(spec["inputs"]), **spec.get("params", {}))


def create_substrate(
    unit_params: Mapping[int, Mapping[str, Any]] | Sequence[Mapping[str, Any]],
    unit_labels: Sequence[str] | UnitLabels | None = None,
    *,
    labels: Sequence[str] | UnitLabels | None = None,
) -> Substrate:
    """Build a :class:`~pyphi.substrate.Substrate` from per-node specifications.

    Each node names a ``mechanism`` (a key in :data:`MECHANISMS`), its
    ``inputs``, and a ``params`` dict. The resulting substrate TPM matches the
    ``dynamic_tpm`` of the ``substrate_modeler`` library, in which the present
    state equals the past state.

    Parameters
    ----------
    unit_params : Mapping[int, Mapping] or Sequence[Mapping]
        Either an integer-keyed mapping (nodes taken in sorted key order) or an
        ordered iterable of node specs. Each spec is a dict with keys:

        - ``"mechanism"`` (str): mechanism name, **or**
        - ``"composite"`` (list of sub-specs) plus optional
          ``"mechanism_combination"`` (str, default ``"selective"``) and
          ``"combination_params"`` (dict);
        - ``"inputs"`` (tuple[int]): the unit's input indices;
        - ``"params"`` (dict): mechanism parameters (e.g. ``input_weights``,
          ``determinism``, ``threshold``, ``weight_scale_mapping``).
    unit_labels : Sequence[str] or UnitLabels, optional
        Node labels. Defaults to ``A, B, C, ...``.
    labels : Sequence[str] or UnitLabels, optional
        Alias for ``unit_labels`` (retained for compatibility). Cannot be
        combined with ``unit_labels``.

    Returns
    -------
    Substrate
        A PyPhi substrate.

    Raises
    ------
    TypeError
        If ``unit_params`` is a mapping whose keys are not all integers, a spec
        has a key not listed above, or ``params`` or ``combination_params``
        names an option the mechanism or combination does not take.
    ValueError
        If the ``input_weights`` of a weighted mechanism
        (:data:`~pyphi.substrate_generator.mechanisms.WEIGHTED`) does not have
        one weight for each input it is paired with: every input, or, for
        ``modulated_sigmoid`` and ``stabilized_sigmoid``, every input that is
        not a modulator.

    Notes
    -----
    Weights and connectivity are kept apart. Each mechanism, including each
    sub-mechanism of a composite unit, uses its own ``input_weights``, paired
    with its own ``inputs`` in order, so two sub-mechanisms that read the same
    input keep their separate weights. A weighted mechanism given no
    ``input_weights`` weights every input by 1.

    The connectivity matrix is the union, over a node's (sub-)mechanisms, of
    the units each one reads: its ``inputs`` and its modulators. An input is a
    connection whatever its weight, including a weight of 0. State-dependent
    mechanisms
    (:data:`~pyphi.substrate_generator.mechanisms.STATE_DEPENDENT`) read the
    unit's own state, so the unit is also connected to itself; this does not
    alter any weight the spec gives for that self-connection.
    """
    if isinstance(unit_params, Mapping):
        if not all(isinstance(k, int) for k in unit_params):
            raise TypeError(
                "unit_params mapping must be keyed by integer node index; "
                "pass an ordered list otherwise"
            )
        specs = [unit_params[k] for k in sorted(unit_params)]
    else:
        specs = list(unit_params)
    for j, spec in enumerate(specs):
        _check_spec(spec, f"the spec of node {j}")

    n = len(specs)
    cm = np.zeros((n, n), dtype=int)
    functions: list[Callable] = []
    for j, spec in enumerate(specs):
        for i in _connectivity_indices(spec):
            cm[i, j] = 1
        # A state-dependent unit reads its own state.
        if _is_state_dependent(spec):
            cm[j, j] = 1
        functions.append(_unit_function(spec))

    if unit_labels is not None and labels is not None:
        raise TypeError("pass unit_labels, not both unit_labels and labels")
    resolved_labels = unit_labels if unit_labels is not None else labels
    if resolved_labels is None:
        resolved_labels = _default_labels(n)
    elif not isinstance(resolved_labels, UnitLabels):
        resolved_labels = UnitLabels(tuple(resolved_labels), range(n))
    # The matrix handed to the unit functions carries a weight of 1 on every
    # connection. Only a weighted mechanism without ``input_weights`` reads it.
    weight_matrix = cm.astype(float)
    is_sparse = any(int(cm[:, j].sum()) < n for j in range(n))
    if is_sparse and all(_spec_uses_only_builtins(spec) for spec in specs):
        factored = _build_factored_tpm(functions, weight_matrix, cm, {})
        return Substrate.from_factored(factored, cm=cm, unit_labels=resolved_labels)
    tpm = build_tpm(functions, weight_matrix)
    return Substrate(tpm, cm=cm, unit_labels=resolved_labels)


def random_substrate(
    n: int,
    *,
    seed: int,
    epsilon: float = 0.0,
    cm: NDArray[np.int_] | None = None,
) -> Substrate:
    """A seeded random binary substrate of ``n`` units.

    Each unit's ON probability, for every configuration of its parents, is
    drawn independently and uniformly from ``(epsilon, 1 − epsilon)`` using an
    isolated generator seeded with ``seed``, so the substrate is exactly
    reproducible from ``(n, seed, epsilon, cm)``.

    When ``cm`` is sparse, each unit's conditional table is sampled strictly
    over its connected parents in factored form (:class:`FactoredTPM`), so the
    generated TPM respects ``cm`` and scales past the dense ``2ⁿ`` ceiling.

    Parameters
    ----------
    n : int
        Number of binary units (must be ``>= 1``).
    seed : int
        Seed for the isolated random generator.
    epsilon : float, optional
        Margin keeping probabilities away from 0 and 1 (must satisfy
        ``0 <= epsilon < 0.5``); ``0.0`` (the default) permits
        near-deterministic rows.
    cm : numpy.ndarray, optional
        Square ``n × n`` connectivity matrix. If ``None``, every unit is
        connected to every unit, itself included.

    Returns
    -------
    Substrate
        The sampled substrate.

    Raises
    ------
    ValueError
        If ``n < 1``, ``epsilon`` is outside ``[0, 0.5)``, or ``cm`` is not an
        ``n × n`` matrix.
    """
    if isinstance(n, bool) or not isinstance(n, Integral) or int(n) < 1:
        raise ValueError(f"n must be a positive integer; got {n!r}")
    n = int(n)
    if not (0.0 <= epsilon < 0.5):
        raise ValueError(f"epsilon must satisfy 0 <= epsilon < 0.5; got {epsilon!r}")
    rng = np.random.default_rng(seed)
    if cm is None:
        tpm = rng.uniform(epsilon, 1.0 - epsilon, size=(2**n, n))
        return Substrate(tpm, cm=None)
    cm_arr = np.asarray(cm)
    if cm_arr.ndim != 2 or cm_arr.shape != (n, n):
        raise ValueError(f"cm must have shape ({n}, {n}); got {cm_arr.shape}")
    cm_bin = (cm_arr != 0).astype(int)
    if cm_bin.all():
        tpm = rng.uniform(epsilon, 1.0 - epsilon, size=(2**n, n))
        return Substrate(tpm, cm=cm_bin)
    from pyphi.core.tpm.factored import FactoredTPM

    tables: list[NDArray[np.float64]] = []
    parents_list: list[tuple[int, ...]] = []
    for j in range(n):
        parents = tuple(int(i) for i in np.nonzero(cm_bin[:, j])[0])
        p_on = rng.uniform(epsilon, 1.0 - epsilon, size=(2,) * len(parents))
        tables.append(np.stack((1.0 - p_on, p_on), axis=-1))
        parents_list.append(parents)
    factored = FactoredTPM.from_factors(tables, parents_list)
    return Substrate.from_factored(factored, cm=cm_bin)
