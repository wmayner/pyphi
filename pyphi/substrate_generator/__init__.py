# substrate_generator/__init__.py
"""Build a substrate of binary units from weights, or one unit at a time.

- :func:`build_substrate` takes a weight matrix and a unit function, such as a
  logistic function, for all units or for each one.
- :func:`create_substrate` takes a specification of each unit: its mechanism,
  its inputs and its parameters. Use it for logic gates, for units whose
  parameters differ, and for units that combine several mechanisms.
- :func:`random_substrate` draws the transition probabilities at random from a
  seed.

To make a substrate from a transition probability matrix you already have, use
:class:`~pyphi.substrate.Substrate`.
"""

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
from numpy.typing import ArrayLike
from numpy.typing import NDArray
from scipy.special import expit

from pyphi._units import as_integer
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
from .mechanisms import look_up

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
        func = look_up(unit_function, UNIT_FUNCTIONS, "unit function")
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


def _weight_matrix(weights: ArrayLike) -> NDArray[Any]:
    """Return ``weights`` as an array, after checking that it is a square matrix."""
    weights = np.asarray(weights)
    if weights.ndim != 2 or weights.shape[0] != weights.shape[1]:
        raise ValueError("weights must be a square matrix")
    if not np.isfinite(weights).all():
        raise ValueError("weights must be finite numbers")
    return weights


def _resolve_unit_functions(
    unit_functions: str | Callable | Iterable[str | Callable],
    n: int,
    kwargs: Mapping[str, Any],
) -> list[Callable]:
    """Check ``unit_functions`` and return one callable per unit."""
    if isinstance(unit_functions, str) or callable(unit_functions):
        choices: list[str | Callable] = [unit_functions] * n
    else:
        choices = list(unit_functions)
        if len(choices) != n:
            raise ValueError(
                "Number of unit functions must match number of nodes in weight matrix"
            )
    functions = [look_up(choice, UNIT_FUNCTIONS, "unit function") for choice in choices]
    _check_unit_function_kwargs(functions, kwargs)
    return functions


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


def _is_local_builtin(
    func: Callable, element: int, cm: NDArray[np.int_], kwargs: Mapping[str, Any]
) -> bool:
    """Whether ``func`` is a built-in unit function reading only ``cm[:, element]``.

    ``kwargs`` are the parameters that every unit function will be called with.
    """
    base, bound = _unwrap_partial(func)
    bound = {**bound, **kwargs}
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
    weights: ArrayLike,
    **kwargs,
):
    """Return the state-by-unit TPM of binary units with the given weights.

    The transition probability matrix (TPM) gives, for every current state of the
    substrate, the probability that each unit is ON at the next step.
    :func:`build_substrate` takes the same arguments and returns a
    :class:`~pyphi.substrate.Substrate`, ready to analyze.

    Parameters
    ----------
    unit_functions : str or Callable or Iterable[str or Callable]
        One function for all units, or an iterable with one per unit. Each is a
        name or a callable, as described in :func:`build_substrate`.
    weights : array_like
        Square ``N × N`` weight matrix; ``weights[i, j]`` is the weight from unit
        ``i`` to unit ``j``.
    **kwargs : Any
        Parameters passed to every unit function, as described in
        :func:`build_substrate`.

    Returns
    -------
    numpy.ndarray
        An array of shape ``(2,) * N + (N,)``. Entry ``tpm[(*state, j)]`` is the
        probability that unit ``j`` is ON at the next step when the current state
        is ``state``.

    Raises
    ------
    ValueError
        If ``weights`` is not a square matrix of finite numbers, a name is unknown,
        or the number of unit functions is not ``N``.
    TypeError
        If a keyword is not a parameter of any of the unit functions.

    Examples
    --------
    Two units, each the only input of the other. When A is ON and B is OFF, A is
    probably OFF at the next step and B probably ON:

    >>> import numpy as np
    >>> weights = np.array([[0.0, 1.0], [1.0, 0.0]])
    >>> tpm = build_tpm("sigmoid", weights, determinism=2.0)
    >>> tpm[1, 0].round(3)
    array([0.119, 0.881])
    """
    weights = _weight_matrix(weights)
    N = weights.shape[0]
    resolved_funcs = _resolve_unit_functions(unit_functions, N, kwargs)
    cm = (weights != 0).astype(int)
    tpm = np.empty([2] * N + [N], dtype=np.float64)
    scalar_elements: list[tuple[int, Callable]] = []
    for element, unit_func in enumerate(resolved_funcs):
        if _is_local_builtin(unit_func, element, cm, kwargs):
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
    weights: ArrayLike,
    unit_labels: UnitLabels | None = None,
    **kwargs,
):
    """Build a substrate of binary units from a weight matrix and unit functions.

    A unit function gives the probability that a unit is ON at the next step, from
    the current state and the weights of the unit's inputs. Unit ``i`` is an input
    to unit ``j`` wherever ``weights[i, j]`` is not 0. When units differ in their
    parameters, or are logic gates of particular inputs, :func:`create_substrate`
    is usually simpler.

    Parameters
    ----------
    unit_functions : str or Callable or Iterable[str or Callable]
        One function for all units, or an iterable with one per unit. Each is a
        name (listed under Notes) or a callable
        ``f(element, weights, state, **kwargs)`` that returns the probability that
        unit ``element`` is ON at the next step when the current state is
        ``state``, a tuple of 0s and 1s.
    weights : array_like
        Square ``N × N`` weight matrix; ``weights[i, j]`` is the weight from unit
        ``i`` to unit ``j``.
    unit_labels : UnitLabels or Sequence[str], optional
        The units' labels, in order. Defaults to ``A, B, C, ...``.
    **kwargs : Any
        Parameters passed to every unit function, such as ``determinism`` for
        ``"sigmoid"``. Each must be a parameter of at least one of the functions;
        this is not checked when one of them is your own and accepts ``**kwargs``.
        To give units different parameters, pass one :func:`functools.partial` per
        unit, or use :func:`create_substrate`.

    Returns
    -------
    Substrate
        The substrate. Its connectivity matrix is 1 wherever ``weights`` is not 0.

    Raises
    ------
    ValueError
        If ``weights`` is not a square matrix of finite numbers, a name is unknown,
        or the number of unit functions is not ``N``.
    TypeError
        If a keyword is not a parameter of any of the unit functions.

    Notes
    -----
    The names are the keys of ``pyphi.substrate_generator.UNIT_FUNCTIONS``:

    - ``"sigmoid"`` and ``"ising"`` are logistic functions of the weighted input,
      with each input's state as −1 or +1. The first has a slope
      (``determinism``), the second a ``temperature``, its inverse.
    - ``"or"``, ``"and"`` and ``"parity"``, with their negations ``"nor"``,
      ``"nand"`` and ``"nparity"``, are logic gates for any number of inputs of
      weight 1.
    - ``"gaussian"`` and ``"naka_rushton"`` are other functions of the weighted
      input, and ``"boolean"`` is an arbitrary truth table.
    - Every mechanism in :mod:`pyphi.substrate_generator.mechanisms` can be named
      too. Its two-input AND and OR gates are called ``"and_gate"`` and
      ``"or_gate"`` here, and ``"and"`` and ``"or"`` in :func:`create_substrate`.

    Examples
    --------
    >>> import numpy as np
    >>> weights = np.array([[0.2, 0.8], [0.8, 0.2]])
    >>> substrate = build_substrate("sigmoid", weights, determinism=3.0)
    >>> substrate.unit_labels
    UnitLabels(('A', 'B'))

    One function per unit:

    >>> weights = np.array([[0, 1, 1], [1, 0, 1], [1, 1, 0]])
    >>> gates = build_substrate(["or", "and", "parity"], weights)
    """
    weights = _weight_matrix(weights)
    N = weights.shape[0]
    if unit_labels is None:
        unit_labels = _default_labels(N)
    resolved_funcs = _resolve_unit_functions(unit_functions, N, kwargs)
    cm = (weights != 0).astype(int)
    is_sparse = any(int(cm[:, j].sum()) < N for j in range(N))
    all_local = all(
        _is_local_builtin(f, j, cm, kwargs) for j, f in enumerate(resolved_funcs)
    )
    if all_local and (
        is_sparse
        or any(_unwrap_partial(f)[0] is ising.probability for f in resolved_funcs)
    ):
        factored = _build_factored_tpm(resolved_funcs, weights, cm, kwargs)
        return Substrate.from_factored(factored, cm=cm, unit_labels=unit_labels)
    tpm = build_tpm(resolved_funcs, weights, **kwargs)
    return Substrate(tpm, cm=cm, unit_labels=unit_labels)


def _sub_specs(spec: Mapping[str, Any]):
    """Yield the simple specifications in a unit's specification.

    A specification that is not composite is itself the only one.
    """
    if "composite" in spec:
        yield from spec["composite"]
    else:
        yield spec


def _connectivity_indices(spec: Mapping[str, Any]):
    """Yield every unit that a unit's specification reads: inputs and modulators.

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
    """Whether a mechanism in a unit's specification reads the unit's own state."""
    return any(
        _unwrap_partial(look_up(sub["mechanism"], MECHANISMS, "mechanism"))[0]
        in _STATE_DEPENDENT_FUNCS
        for sub in _sub_specs(spec)
    )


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
    """Return the keyword options of ``func`` after its first ``skip`` parameters.

    ``None`` means that ``func`` is not one of PyPhi's and accepts any keyword.
    """
    params = list(inspect.signature(func).parameters.values())
    builtin = func in MECHANISMS.values() or func in MECHANISM_COMBINATIONS.values()
    if not builtin and any(p.kind is p.VAR_KEYWORD for p in params):
        return None
    return {
        p.name
        for p in params[skip:]
        if p.kind not in (p.VAR_POSITIONAL, p.VAR_KEYWORD) and p.name != "inputs"
    }


def _check_spec(spec: Mapping[str, Any], where: str, size: int | None = None) -> None:
    """Raise for a unit specification that would silently build a different substrate.

    A misspelt key or parameter would otherwise be dropped and the parameter
    left at its default, and ``input_weights`` of the wrong length would be
    paired with the wrong inputs; both change the substrate without warning.

    Parameters
    ----------
    spec : Mapping[str, Any]
        The specification.
    where : str
        What the specification is, for the error messages.
    size : int, optional
        The number of units in the substrate. If it is given, ``"inputs"`` is
        required, and each of them must be one of these units.

    Raises
    ------
    TypeError
        If the specification has a key or parameter it does not use, if ``"inputs"``
        is required and missing, or if an input is not an integer.
    ValueError
        If the name of a mechanism or combination rule is unknown, if an input is not
        a unit of the substrate, or if a weighted mechanism's ``input_weights`` does
        not have one weight for each input it is paired with.
    """
    if "composite" in spec:
        _reject_unknown(spec, _COMPOSITE_SPEC_KEYS, where)
        combine = look_up(
            spec.get("mechanism_combination", "selective"),
            MECHANISM_COMBINATIONS,
            "combination rule",
        )
        options = _named_options(combine, 1)
        if options is not None:
            _reject_unknown(
                spec.get("combination_params", {}),
                options,
                f"{where}'s combination_params",
            )
        for k, sub in enumerate(spec["composite"]):
            _check_spec(sub, f"{where}'s composite[{k}]", size)
        return
    _reject_unknown(spec, _SIMPLE_SPEC_KEYS, where)
    inputs = spec.get("inputs")
    if inputs is not None:
        for index in inputs:
            unit = as_integer(f"each of the 'inputs' in {where}", index)
            if size is not None and not 0 <= unit < size:
                raise ValueError(
                    f"{where} has the input {unit}, but the unit indices are 0 to "
                    f"{size - 1}"
                )
    elif size is not None:
        raise TypeError(f"{where} needs 'inputs', the indices of the units it reads")
    mechanism = spec.get("mechanism")
    options = _named_options(look_up(mechanism, MECHANISMS, "mechanism"), 3)
    if options is None:
        return
    params = spec.get("params", {})
    _reject_unknown(params, options, f"{where}'s params")
    input_weights = params.get("input_weights")
    if mechanism in WEIGHTED and input_weights is not None and inputs is not None:
        expected, paired_with = input_weight_count(mechanism, tuple(inputs), params)
        if len(input_weights) != expected:
            raise ValueError(
                f"{where}: {mechanism} has {expected} {paired_with} but "
                f"{len(input_weights)} input_weights"
            )


def _spec_uses_only_builtins(spec: Mapping[str, Any]) -> bool:
    """Return whether every mechanism in ``spec`` is one of the built-in mechanisms."""
    return all(
        look_up(sub["mechanism"], MECHANISMS, "mechanism") in _BUILTIN_MECHANISM_FUNCS
        for sub in _sub_specs(spec)
    )


def _unit_function(spec: Mapping[str, Any]) -> Callable:
    """Return the unit function ``f(element, weights, state)`` for ``spec``."""
    if "composite" in spec:
        return composite(
            spec["composite"],
            spec.get("mechanism_combination", "selective"),
            **spec.get("combination_params", {}),
        )
    base = look_up(spec["mechanism"], MECHANISMS, "mechanism")
    return partial(base, inputs=tuple(spec["inputs"]), **spec.get("params", {}))


def create_substrate(
    unit_params: Mapping[int, Mapping[str, Any]] | Sequence[Mapping[str, Any]],
    unit_labels: Sequence[str] | UnitLabels | None = None,
    *,
    labels: Sequence[str] | UnitLabels | None = None,
) -> Substrate:
    """Build a substrate of binary units from one specification per unit.

    A specification names the unit's mechanism (the rule that gives its probability
    of being ON), its inputs and the mechanism's parameters. Use this for logic
    gates, for units whose mechanisms or parameters differ, and for composite units,
    which combine several mechanisms. For many units that differ only in their
    weights, :func:`build_substrate` is simpler.

    Parameters
    ----------
    unit_params : Sequence[Mapping] or Mapping[int, Mapping]
        One specification per unit, in unit order. The keys of a mapping are the
        unit indices, from 0 to the number of units minus 1. Each specification is a
        dict with the keys

        - ``"mechanism"`` : a name in
          :data:`~pyphi.substrate_generator.mechanisms.MECHANISMS`, such as
          ``"copy"``, ``"and"`` or ``"sigmoid"``, or a function like the ones there,
          ``f(element, weights, state, *, inputs, **params)``;
        - ``"inputs"`` : a tuple with the indices of the units it reads;
        - ``"params"`` : a dict with the mechanism's parameters, such as
          ``input_weights`` and ``determinism``, which
          :mod:`pyphi.substrate_generator.mechanisms` describes. Optional if the
          mechanism requires none.

        A composite unit has these keys instead:

        - ``"composite"`` : a list of specifications of the form above;
        - ``"mechanism_combination"`` : how to combine their probabilities, a name
          such as ``"average"`` or a callable (see
          :mod:`pyphi.substrate_generator.mechanism_combinations`). Optional; the
          default is ``"selective"``;
        - ``"combination_params"`` : a dict with the combination's parameters.
          Optional.
    unit_labels : Sequence[str] or UnitLabels, optional
        The units' labels, in order. Defaults to ``A, B, C, ...``.
    labels : Sequence[str] or UnitLabels, optional
        Another name for ``unit_labels``. Give only one of the two.

    Returns
    -------
    Substrate
        The substrate.

    Raises
    ------
    TypeError
        If a specification has an unknown key or no ``"inputs"``, if ``"params"`` or
        ``"combination_params"`` has a name that the mechanism or combination does
        not take or lacks one that it requires, if an input is not an integer, or if
        both ``unit_labels`` and ``labels`` are given.
    ValueError
        If the name of a mechanism or combination is unknown, if the keys of a
        mapping or the inputs are not unit indices, or if ``input_weights`` does not
        have one weight for each input. For ``"modulated_sigmoid"`` and
        ``"stabilized_sigmoid"``, modulators are not counted as inputs.

    Notes
    -----
    A unit is connected to every unit it reads: its inputs, its modulators and, for
    a mechanism that depends on the unit's own state, itself. An input is a
    connection even if its weight is 0, whereas in :func:`build_substrate` a weight
    of 0 means no connection.

    A weighted mechanism without ``input_weights`` gives every input a weight of 1.
    The mechanisms of a composite unit keep their own weights, even for an input
    that they share.

    Examples
    --------
    >>> substrate = create_substrate(
    ...     [
    ...         {"mechanism": "or", "inputs": (1, 2)},
    ...         {"mechanism": "and", "inputs": (0, 2)},
    ...         {"mechanism": "xor", "inputs": (0, 1)},
    ...     ]
    ... )
    >>> substrate.cm.tolist()
    [[0, 1, 1], [1, 0, 1], [1, 1, 0]]
    """
    if isinstance(unit_params, Mapping):
        units = range(len(unit_params))
        if set(unit_params) != set(units):
            raise ValueError(
                f"the keys of unit_params must be the unit indices 0 to {units[-1]}; "
                f"got {list(unit_params)}"
            )
        specs = [unit_params[j] for j in units]
    else:
        specs = list(unit_params)
    n = len(specs)
    for j, spec in enumerate(specs):
        _check_spec(spec, f"the spec of node {j}", n)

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
    """Return a random substrate of ``n`` binary units, reproducible from ``seed``.

    For each unit and each configuration of its inputs, the probability that the
    unit is ON at the next step is drawn independently and uniformly between
    ``epsilon`` and ``1 − epsilon``.

    Parameters
    ----------
    n : int
        Number of units, at least 1.
    seed : int
        Seed of the random number generator. The same ``n``, ``seed``, ``epsilon``
        and ``cm`` always give the same substrate.
    epsilon : float, optional
        How far every probability stays from 0 and 1; at least 0 and less than
        0.5. At 0 (the default) some units can be nearly deterministic.
    cm : numpy.ndarray, optional
        ``n × n`` connectivity matrix; a nonzero ``cm[i, j]`` makes unit ``i`` an
        input to unit ``j``. By default every unit is an input to every unit,
        itself included.

    Returns
    -------
    Substrate
        The random substrate.

    Raises
    ------
    ValueError
        If ``n < 1``, ``epsilon`` is outside ``[0, 0.5)``, or ``cm`` is not an
        ``n × n`` matrix.

    Notes
    -----
    Without a ``cm``, the full matrix of ``2ⁿ`` rows is drawn and stored. With one
    that leaves out connections, each unit's probabilities are stored only for the
    configurations of its own inputs, so a sparse substrate can have many more
    units.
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
