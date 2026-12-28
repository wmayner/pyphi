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
from collections.abc import Iterator
from collections.abc import Mapping
from collections.abc import Sequence
from functools import partial
from numbers import Integral
from typing import Any

import numpy as np

# Before scipy.special, which the modules of this package import. In the other order,
# SciPy 1.18 and 2.0 raise an error if another thread is importing scipy.linalg.
import scipy.linalg  # noqa: F401
from numpy.typing import ArrayLike
from numpy.typing import NDArray

from pyphi._units import as_integer
from pyphi._units import in_order
from pyphi.labels import UnitLabels
from pyphi.substrate import Substrate

from . import ising
from . import unit_functions
from .mechanism_combinations import MECHANISM_COMBINATIONS
from .mechanism_combinations import Composite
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
    "logical_or": unit_functions.logical_or_function,
    "logical_and": unit_functions.logical_and_function,
    **MECHANISMS,
}

# Tuples, because a user's callable object may not be hashable.
_BUILT_IN = tuple(UNIT_FUNCTIONS.values())
_READS_OWN_STATE = tuple(MECHANISMS[name] for name in STATE_DEPENDENT)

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


def _reject_iterators(parameters: Mapping[str, Any], where: str) -> None:
    """Raise ``TypeError`` for a generator or another iterator.

    It is empty when it is read again, so a unit would silently lose its inputs. Nested
    mappings and the parameters bound by :func:`functools.partial` are checked too.
    """
    for name, value in parameters.items():
        if isinstance(value, Iterator):
            raise TypeError(
                f"{where}: {name!r} is an iterator, which can be read only once; pass "
                "a tuple or a list"
            )
        nested = value.keywords if isinstance(value, partial) else value
        if isinstance(nested, Mapping):
            _reject_iterators(nested, where)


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
    """Return one callable per unit, bound to the parameters, after checking them."""
    if isinstance(unit_functions, str) or callable(unit_functions):
        choices: list[str | Callable] = [unit_functions] * n
    else:
        choices = list(in_order("unit functions", unit_functions))
        if len(choices) != n:
            raise ValueError(
                f"got {len(choices)} unit functions for {n} units; give one for each "
                "unit, or a single one for all"
            )
    functions = [look_up(choice, UNIT_FUNCTIONS, "unit function") for choice in choices]
    _check_unit_function_kwargs(functions, kwargs)
    bound = [partial(function, **kwargs) for function in functions]
    for function in bound:
        _reject_iterators(function.keywords, "the parameters of the unit functions")
    return bound


def _unwrap(function: Callable) -> tuple[Callable, Mapping[str, Any]]:
    """Return a function without its :func:`functools.partial`, and what that bound."""
    if isinstance(function, partial) and not function.args:
        return function.func, function.keywords
    return function, {}


def _is_built_in(function: Callable) -> bool:
    """Return whether a unit function is one of PyPhi's, with parameters or not.

    These take an array of states, and depend only on the units in :func:`_units_read`.
    """
    base, _ = _unwrap(function)
    if isinstance(base, Composite):
        return all(map(_is_built_in, base.mechanisms))
    return base in _BUILT_IN


def _units_read(function: Callable, element: int, weights: NDArray[Any]) -> set[int]:
    """Return the units that a unit function reads, as its parameters say."""
    base, parameters = _unwrap(function)
    if isinstance(base, Composite):
        return set().union(*(_units_read(f, element, weights) for f in base.mechanisms))
    inputs = parameters.get("inputs")
    if inputs is None:
        inputs = np.flatnonzero(weights[:, element])
    modulation = parameters.get("modulation") or {}
    if not isinstance(modulation, Mapping):
        raise TypeError(
            "modulation has to be a dict with the keys 'modulator', 'threshold' and "
            f"'determinism'; got {modulation!r}"
        )
    units = {int(i) for i in (*inputs, *modulation.get("modulator", ()))}
    return units | {element} if base in _READS_OWN_STATE else units


def _states(units: tuple[int, ...], n: int) -> NDArray[np.int8]:
    """Return every state of some of the ``n`` units, one per row, with the others OFF.

    The last of ``units`` changes fastest, as in an array with one axis for each.
    """
    states = np.zeros((2 ** len(units), n), dtype=np.int8)
    for k, unit in enumerate(reversed(units)):
        states[:, unit] = np.arange(len(states)) >> k & 1
    return states


def _probability_tables(
    functions: Sequence[Callable], weights: NDArray[Any]
) -> Iterator[tuple[tuple[int, ...], NDArray[np.float64]]]:
    """Yield the units that each unit can depend on, and its table of probabilities.

    The table has one axis for each of these units and a last one for OFF and ON. A
    function that is not one of PyPhi's can depend on all units, and takes one state at a
    time.
    """
    n = len(functions)
    units, states = (), _states((), n)
    for element, function in enumerate(functions):
        built_in = _is_built_in(function)
        read = _units_read(function, element, weights) if built_in else range(n)
        # Units with the same inputs share the array of states.
        if tuple(sorted(read)) != units:
            units = tuple(sorted(read))
            states = _states(units, n)
        base, parameters = _unwrap(function)
        off_and_on = getattr(base, "off_and_on", None) if built_in else None
        if off_and_on is not None:
            off, on = off_and_on(element, weights, states, **parameters)
        else:
            if built_in:
                on = function(element, weights, states)
            else:
                on = np.array(
                    [
                        float(function(element, weights, tuple(s)))
                        for s in states.tolist()
                    ]
                )
            off = 1 - on
        yield units, np.stack((off, on), axis=-1).reshape((2,) * len(units) + (2,))


def _substrate(
    functions: Sequence[Callable],
    weights: NDArray[Any],
    cm: NDArray[Any],
    unit_labels: Sequence[str] | UnitLabels | None,
) -> Substrate:
    """Return the substrate of units with the given functions and connections."""
    if not functions:
        raise ValueError("a substrate needs at least one unit")
    if unit_labels is None:
        unit_labels = _default_labels(len(functions))
    units, tables = zip(*_probability_tables(functions, weights), strict=True)
    return Substrate.from_factors(tables, units, cm=cm, unit_labels=unit_labels)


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
        If a keyword is not a parameter of any of the unit functions, or if its value is
        an iterator, such as a generator.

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
    n = len(weights)
    functions = _resolve_unit_functions(unit_functions, n, kwargs)
    tpm = np.empty((2,) * n + (n,))
    for element, (units, table) in enumerate(_probability_tables(functions, weights)):
        shape = [2 if i in units else 1 for i in range(n)]
        tpm[..., element] = table[..., 1].reshape(shape)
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
        The substrate. Its connections are the weights other than 0 that make a
        difference to a unit's probabilities.

    Raises
    ------
    ValueError
        If ``weights`` is not a square matrix of finite numbers, a name is unknown,
        the number of unit functions is not ``N``, or a unit's probabilities depend on
        a unit whose weight is 0.
    TypeError
        If a keyword is not a parameter of any of the unit functions, or if its value is
        an iterator, such as a generator.

    Notes
    -----
    The names are the keys of ``pyphi.substrate_generator.UNIT_FUNCTIONS``:

    - ``"sigmoid"`` and ``"ising"`` are logistic functions of the weighted input,
      with each input's state as −1 or +1. The first has a slope
      (``determinism``), the second a ``temperature``, its inverse.
    - ``"gaussian"`` and ``"naka_rushton"`` are other functions of the weighted
      input. ``"logical_or"`` and ``"logical_and"`` compare it with a threshold.
    - ``"or"``, ``"and"`` and ``"parity"``, with their negations ``"nor"``,
      ``"nand"`` and ``"nparity"``, are logic gates for any number of inputs. They
      ignore the size of the weights. ``"boolean"`` is an arbitrary truth table.
    - The others are described in :mod:`pyphi.substrate_generator.mechanisms`.
      :func:`create_substrate` takes these and the logic gates too.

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
    functions = _resolve_unit_functions(unit_functions, len(weights), kwargs)
    return _substrate(functions, weights, (weights != 0).astype(int), unit_labels)


_SIMPLE_SPEC_KEYS = ("mechanism", "inputs", "params")
_COMPOSITE_SPEC_KEYS = ("composite", "mechanism_combination", "combination_params")


def _reject_unknown(
    names: Iterable[str],
    allowed: Iterable[str],
    what: str,
    params: Iterable[str] = (),
) -> None:
    """Raise ``TypeError`` for a name outside ``allowed``, with a suggestion.

    The suggestion is a similar name or, for a name in ``params``, to give it in the
    entry ``"params"``.
    """
    allowed = sorted(allowed)
    for name in names:
        if name not in allowed:
            close = difflib.get_close_matches(name, allowed, n=1)
            hint = f" Did you mean {close[0]!r}?" if close else ""
            if name in params:
                hint = f" Give it in 'params', as in 'params': {{{name!r}: ...}}."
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


_MECHANISM_PARAMS = {
    name
    for mechanism in MECHANISMS.values()
    for name in _named_options(mechanism, 3) or ()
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
        is required and missing, if a value is an iterator, or if an input is not an
        integer.
    ValueError
        If the name of a mechanism or combination rule is unknown, if an input is not
        a unit of the substrate, or if a weighted mechanism's ``input_weights`` does
        not have one weight for each input it is paired with.
    """
    composite_unit = "composite" in spec
    keys = _COMPOSITE_SPEC_KEYS if composite_unit else _SIMPLE_SPEC_KEYS
    _reject_unknown(spec, keys, where, () if composite_unit else _MECHANISM_PARAMS)
    _reject_iterators(spec, where)
    if composite_unit:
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
        inputs = tuple(in_order(f"'inputs' in {where}", inputs))
        expected, paired_with = input_weight_count(mechanism, inputs, params)
        if len(input_weights) != expected:
            raise ValueError(
                f"{where}: {mechanism} has {expected} {paired_with} but "
                f"{len(input_weights)} input_weights"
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

    Returns
    -------
    Substrate
        The substrate.

    Raises
    ------
    TypeError
        If a specification has an unknown key or no ``"inputs"``, if ``"params"`` or
        ``"combination_params"`` has a name that the mechanism or combination does
        not take or lacks one that it requires, if ``"inputs"``, ``"composite"`` or a
        parameter is an iterator, such as a generator, or if an input is not an integer.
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
        _check_spec(spec, f"the spec of unit {j}", n)

    functions = [_unit_function(spec) for spec in specs]
    cm = np.zeros((n, n), dtype=int)
    for j, function in enumerate(functions):
        cm[list(_units_read(function, j, cm)), j] = 1
    # Every connection has a weight of 1. Only a weighted mechanism without
    # ``input_weights`` reads it.
    return _substrate(functions, cm.astype(float), cm, unit_labels)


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
        return Substrate(tpm)
    cm_arr = np.asarray(cm)
    if cm_arr.ndim != 2 or cm_arr.shape != (n, n):
        raise ValueError(f"cm must have shape ({n}, {n}); got {cm_arr.shape}")
    cm_bin = (cm_arr != 0).astype(int)
    if cm_bin.all():
        tpm = rng.uniform(epsilon, 1.0 - epsilon, size=(2**n, n))
        return Substrate(tpm)

    tables: list[NDArray[np.float64]] = []
    parents_list: list[tuple[int, ...]] = []
    for j in range(n):
        parents = tuple(int(i) for i in np.nonzero(cm_bin[:, j])[0])
        p_on = rng.uniform(epsilon, 1.0 - epsilon, size=(2,) * len(parents))
        tables.append(np.stack((1.0 - p_on, p_on), axis=-1))
        parents_list.append(parents)
    return Substrate.from_factors(tables, parents_list)
