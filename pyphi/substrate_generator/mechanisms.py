# substrate_generator/mechanisms.py
"""Unit mechanisms: rules for the probability that a binary unit is ON.

Each mechanism is a function ``f(element, weights, state, **params)`` that
returns the probability that unit ``element`` is ON at the next step when the
current state of the substrate is ``state``. To use one, give its name, a key of
:data:`MECHANISMS`, to :func:`~pyphi.substrate_generator.create_substrate` or
:func:`~pyphi.substrate_generator.build_substrate`, together with its parameters.

In the formulas, ``sᵢ`` is the current state of input ``i`` (0 or 1), ``xᵢ`` the
same state written as −1 or +1, ``wᵢ`` the weight of the input, ``z`` the unit's
own current state written as −1 or +1, and ``σ(x) = 1 / (1 + e⁻ˣ)`` the logistic
function.

Two groups of mechanisms have special requirements:

- Those in :data:`STATE_DEPENDENT` read the unit's own current state, so the unit
  must be connected to itself.
  :func:`~pyphi.substrate_generator.create_substrate` adds this connection. For
  :func:`~pyphi.substrate_generator.build_substrate`, give the unit a nonzero
  weight to itself.
- Those in :data:`WEIGHTED` take ``input_weights``, one weight per input in the
  order of ``inputs``. The others only need to know which units the inputs are.

``floor`` and ``ceiling`` limit the probability, but do not enter every formula in
the same way.

The mechanisms follow those of Bjørn Juel's ``substrate_modeler`` library, which
was used to build the substrates in Mayner, Juel & Tononi (2024).
"""

import numpy as np
from scipy.special import expit

from .utils import map_to_floor_and_ceil

# Default state-dependent coupling for ``resonator``, keyed by
# ``(unit_state, input_state)`` — the matching paper's coupling factor g.
DEFAULT_WEIGHT_SCALE_MAPPING = {
    (0, 0): 1.0,
    (1, 0): 0.5,
    (0, 1): 0.75,
    (1, 1): 1.5,
}
"""Default factor by which a ``"resonator"`` unit multiplies each input's weight.

The keys are ``(state of the unit, state of the input)``. The values are those of
Mayner, Juel & Tononi (2024), Eq. 25. To use others, see ``weight_scale_mapping`` in
:func:`~pyphi.substrate_generator.mechanisms.resonator`.
"""


def _ordered_inputs(element, weights, inputs):
    """Return the unit's input indices, preserving caller order when given.

    With no explicit ``inputs``, the inputs are the nonzero entries of the
    element's weight column, in ascending index order.
    """
    if inputs is not None:
        return tuple(inputs)
    return tuple(int(i) for i in np.nonzero(weights[:, element])[0])


def _logistic(total_input, determinism, threshold):
    """Return ``σ(determinism · (total_input − threshold))``.

    The logistic saturates at exactly 0 and 1 for arguments of large
    magnitude instead of overflowing.
    """
    return float(expit(determinism * (total_input - threshold)))


def _require_input_count(
    mechanism: str, ins: tuple[int, ...], expected: int, *, at_least: bool = False
) -> None:
    """Validate that ``mechanism`` received the required number of inputs."""
    n = len(ins)
    if (at_least and n < expected) or (not at_least and n != expected):
        relation = "at least " if at_least else "exactly "
        raise ValueError(f"{mechanism} requires {relation}{expected} input(s); got {n}")


def _pattern_set(mechanism, patterns, n_inputs) -> frozenset[tuple[int, ...]]:
    """Return the patterns as a set, after checking that each of them can occur."""
    patterns = frozenset(tuple(pattern) for pattern in patterns)
    for pattern in patterns:
        if len(pattern) != n_inputs or not set(pattern) <= {0, 1}:
            raise ValueError(
                f"{mechanism}: a pattern has one state, 0 or 1, for each of the "
                f"{n_inputs} inputs; got {pattern}"
            )
    return patterns


def look_up(choice, functions, kind):
    """Return the function that a name stands for, or ``choice`` if it is a function.

    Parameters
    ----------
    choice : str or Callable
        The name or function that the user chose.
    functions : Mapping[str, Callable]
        The functions by name.
    kind : str
        What the function is, for the error message.

    Raises
    ------
    ValueError
        If the name is unknown. The message lists all names.
    """
    if callable(choice):
        return choice
    if isinstance(choice, str) and choice in functions:
        return functions[choice]
    raise ValueError(
        f"unknown {kind} {choice!r}; pass a function or one of the names "
        f"{sorted(functions)}"
    )


def _check_weight_count(mechanism, n_expected, input_weights, paired_with="inputs"):
    """Raise unless ``input_weights`` has one weight per paired input."""
    if len(input_weights) != n_expected:
        raise ValueError(
            f"{mechanism} has {n_expected} {paired_with} but "
            f"{len(input_weights)} input_weights"
        )


def input_weight_count(mechanism, inputs, params):
    """Return how many ``input_weights`` a weighted mechanism takes.

    Parameters
    ----------
    mechanism : str
        A name in :data:`WEIGHTED`.
    inputs : Sequence[int]
        The unit's input indices.
    params : Mapping
        The mechanism's parameters. Only ``modulation`` is read, for the
        mechanisms that have modulators.

    Returns
    -------
    tuple[int, str]
        The number of weights, and a description of what they are paired with.
        :func:`modulated_sigmoid` and :func:`stabilized_sigmoid` take one weight
        per input that is not a modulator. The others take one per input;
        for :func:`biased_sigmoid` the last one is the bias factor.
    """
    if mechanism in ("modulated_sigmoid", "stabilized_sigmoid"):
        modulation = params.get("modulation") or {}
        modulator = tuple(modulation.get("modulator", ()))
        return (
            sum(1 for i in inputs if i not in modulator),
            "inputs that are not modulators",
        )
    return len(inputs), "inputs"


def _input_weights(mechanism, element, weights, ins, input_weights):
    """Return the weights of the inputs ``ins``, as a float array.

    ``input_weights``, when given, are the mechanism's own weights, paired
    with ``ins`` in order. Otherwise the weights are read from the element's
    column of the weight matrix.
    """
    if input_weights is None:
        return np.array([weights[i, element] for i in ins], dtype=float)
    _check_weight_count(mechanism, len(ins), input_weights)
    return np.asarray(input_weights, dtype=float)


def sigmoid(
    element,
    weights,
    state,
    *,
    floor=0.0,
    ceiling=1.0,
    determinism=5.0,
    threshold=0.0,
    ising=True,
    inputs=None,
    input_weights=None,
    **kwargs,
):
    """Return the probability that a logistic unit is ON, given its weighted input.

    The probability is

    ``floor + (ceiling − floor) · σ(determinism · (Σᵢ wᵢ xᵢ − threshold))``,

    where ``xᵢ`` is the state of input ``i`` as −1 or +1, ``wᵢ`` its weight and ``σ``
    the logistic function. With the other parameters at their defaults, this is the
    unit of Albantakis et al. (2023), Eq. 60, and of Marshall et al. (2023), Eq. 2
    with ``l = 1``. The papers write ``k`` for ``determinism``.

    Parameters
    ----------
    element : int
        Index of the unit.
    weights : numpy.ndarray
        Weight matrix; ``weights[i, j]`` is the weight from unit ``i`` to unit
        ``j``.
    state : Sequence[int]
        Current state of every unit in the substrate, 0 or 1.
    floor, ceiling : float, optional
        Lowest and highest probability. Default 0 and 1.
    determinism : float, optional
        Slope of the logistic function. The larger it is, the more deterministic
        the unit. Default 5.
    threshold : float, optional
        Weighted input at which the probability is halfway between ``floor`` and
        ``ceiling``. Default 0.
    ising : bool, optional
        If True (the default), read the inputs as −1 and +1; if False, as 0 and
        1.
    inputs : Sequence[int], optional
        Indices of the units it reads. By default, those with a nonzero weight to
        it, in index order.
    input_weights : Sequence[float], optional
        One weight per input, in the order of ``inputs``. By default, the unit's
        column of ``weights``.
    **kwargs : Any
        Ignored.
    """
    ins = _ordered_inputs(element, weights, inputs)
    s = np.array([state[i] for i in ins], dtype=float)
    if ising:
        s = s * 2 - 1
    w = _input_weights("sigmoid", element, weights, ins, input_weights)
    y = _logistic(float(np.sum(s * w)), determinism, threshold)
    return map_to_floor_and_ceil(y, floor, ceiling)


def resonator(
    element,
    weights,
    state,
    *,
    determinism,
    threshold,
    weight_scale_mapping=None,
    floor=0.0,
    ceiling=1.0,
    inputs=None,
    input_weights=None,
    **kwargs,
):
    """Return the probability that a unit whose inputs support its current state is ON.

    Every input pushes the unit toward the state it is already in, by an amount
    that depends on the states of both. The probability is

    ``floor + (ceiling − floor) · σ(determinism · (z · Σᵢ gᵢ wᵢ − threshold))``,

    where ``z`` is the unit's own state as −1 or +1, ``wᵢ`` the weight of input ``i``,
    ``gᵢ`` the factor that ``weight_scale_mapping`` gives for the states of the unit
    and the input, and ``σ`` the logistic function. With positive weights and the
    default factors, an input supports the unit's current state even when its own
    state differs, only less strongly.

    The unit reads its own state, so it must be connected to itself.

    Parameters
    ----------
    element : int
        Index of the unit.
    weights : numpy.ndarray
        Weight matrix; ``weights[i, j]`` is the weight from unit ``i`` to unit
        ``j``.
    state : Sequence[int]
        Current state of every unit in the substrate, 0 or 1.
    determinism : float
        Slope of the logistic function. The larger it is, the more deterministic
        the unit.
    threshold : float
        Value of ``z · Σᵢ gᵢ wᵢ`` at which the probability is halfway between
        ``floor`` and ``ceiling``.
    weight_scale_mapping : Mapping[tuple[int, int], float], optional
        The factor ``g`` for each ``(state of the unit, state of the input)``. By
        default (:data:`DEFAULT_WEIGHT_SCALE_MAPPING`), 1.5 when both are ON, 1
        when both are OFF, 0.75 when only the input is ON, and 0.5 when only the
        unit is ON.
    floor, ceiling : float, optional
        Lowest and highest probability. Default 0 and 1.
    inputs : Sequence[int], optional
        Indices of the units it reads. By default, those with a nonzero weight to
        it, in index order.
    input_weights : Sequence[float], optional
        One weight per input, in the order of ``inputs``. By default, the unit's
        column of ``weights``.
    **kwargs : Any
        Ignored.

    Notes
    -----
    With a slope of 1 and a threshold of 0, this is the state-dependent logistic
    function of Mayner, Juel & Tononi (2024), Eq. 24, evaluated at the inputs'
    current states.
    """
    if weight_scale_mapping is None:
        weight_scale_mapping = DEFAULT_WEIGHT_SCALE_MAPPING
    ins = _ordered_inputs(element, weights, inputs)
    base_weights = _input_weights("resonator", element, weights, ins, input_weights)
    unit_state = state[element]
    w = []
    for i, base in zip(ins, base_weights, strict=True):
        input_state = state[i]
        scale = weight_scale_mapping[(unit_state, input_state)]
        w.append(base * scale if input_state == unit_state else -base * scale)
    spin = np.array([2 * state[i] - 1 for i in ins], dtype=float)
    y = _logistic(float(np.sum(spin * np.array(w))), determinism, threshold)
    return map_to_floor_and_ceil(y, floor, ceiling)


def sor_gate(
    element,
    weights,
    state,
    *,
    pattern_selection=(),
    ceiling=1.0,
    floor=0.0,
    inputs=None,
    **kwargs,
):
    """Return the probability that a detector of chosen input patterns is ON.

    It is ``ceiling`` when the states of the inputs are one of the patterns in
    ``pattern_selection``, and ``floor`` otherwise. The name, ``"sor"``, is short for
    "selective OR".

    Parameters
    ----------
    element : int
        Index of the unit.
    weights : numpy.ndarray
        Weight matrix; ``weights[i, j]`` is the weight from unit ``i`` to unit
        ``j``.
    state : Sequence[int]
        Current state of every unit in the substrate, 0 or 1.
    pattern_selection : Iterable[Sequence[int]], optional
        The patterns that turn the unit ON, each with one state (0 or 1) per
        input, in the order of ``inputs``. Default none.
    ceiling, floor : float, optional
        Probability of being ON with and without a pattern. Default 1 and 0.
    inputs : Sequence[int], optional
        Indices of the units it reads. By default, those with a nonzero weight to
        it, in index order.
    **kwargs : Any
        Ignored.

    Raises
    ------
    ValueError
        If a pattern does not have one state for each input.

    Notes
    -----
    With ``ceiling=0.99`` and ``floor=0.01``, this is the function of the
    configuration detectors in Mayner, Juel & Tononi (2024), Eqs. 27 and 28.
    """
    ins = _ordered_inputs(element, weights, inputs)
    patterns = _pattern_set("sor", pattern_selection, len(ins))
    present = tuple(state[i] for i in ins)
    return ceiling if present in patterns else floor


def mismatch_pattern_detector(
    element,
    weights,
    state,
    *,
    pattern_selection=(),
    ceiling=1.0,
    floor=0.0,
    selectivity=1.0,
    inputs=None,
    **kwargs,
):
    """Return the probability that a pattern detector that reads its own state is ON.

    The response is strong when the input disagrees with the unit's current state
    (a pattern while it is OFF, or no pattern while it is ON) and closer to 0.5
    when it agrees. The probability is

    - ``ceiling`` for a pattern, if the unit is OFF;
    - ``0.5 + (ceiling − 0.5) / selectivity`` for a pattern, if the unit is ON;
    - ``floor`` for no pattern, if the unit is ON;
    - ``0.5 − (0.5 − floor) / selectivity`` for no pattern, if the unit is OFF.

    The unit reads its own state, so it must be connected to itself.

    Parameters
    ----------
    element : int
        Index of the unit.
    weights : numpy.ndarray
        Weight matrix; ``weights[i, j]`` is the weight from unit ``i`` to unit
        ``j``.
    state : Sequence[int]
        Current state of every unit in the substrate, 0 or 1.
    pattern_selection : Iterable[Sequence[int]], optional
        The patterns to detect, each with one state (0 or 1) per input, in the
        order of ``inputs``. Default none.
    ceiling, floor : float, optional
        Probability of being ON with and without a pattern, when the input
        disagrees with the unit's state. Default 1 and 0.
    selectivity : float, optional
        How many times closer to 0.5 the probability is when the input agrees
        with the unit's state. A value below 1 is replaced by its reciprocal. At 1
        (the default) the unit's own state makes no difference.
    inputs : Sequence[int], optional
        Indices of the units it reads. By default, those with a nonzero weight to
        it, in index order.
    **kwargs : Any
        Ignored.

    Raises
    ------
    ValueError
        If ``selectivity`` is not positive, or if a pattern does not have one state
        for each input.
    """
    if selectivity <= 0:
        raise ValueError(
            f"mismatch_pattern_detector requires selectivity > 0; got {selectivity}"
        )
    if not selectivity > 1:
        selectivity = 1 / selectivity
    ins = _ordered_inputs(element, weights, inputs)
    patterns = _pattern_set("mismatch_pattern_detector", pattern_selection, len(ins))
    present = tuple(state[i] for i in ins)
    if state[element] == 1:
        p_pattern = 0.5 + (ceiling - 0.5) / selectivity
        p_no_pattern = floor
    else:
        p_pattern = ceiling
        p_no_pattern = 0.5 - (0.5 - floor) / selectivity
    return p_pattern if present in patterns else p_no_pattern


def gabor_gate(
    element,
    weights,
    state,
    *,
    preferred_states=(),
    ceiling=1.0,
    floor=0.0,
    inputs=None,
    **kwargs,
):
    """Return the probability that a detector of a pattern and its opposite is ON.

    It is ``ceiling`` when the states of the inputs are one of the patterns in
    ``preferred_states``, ``floor`` when they are the opposite of one of them (every
    state flipped), and 0.5 otherwise.

    Parameters
    ----------
    element : int
        Index of the unit.
    weights : numpy.ndarray
        Weight matrix; ``weights[i, j]`` is the weight from unit ``i`` to unit
        ``j``.
    state : Sequence[int]
        Current state of every unit in the substrate, 0 or 1.
    preferred_states : Iterable[Sequence[int]], optional
        The preferred patterns, each with one state (0 or 1) per input, in the
        order of ``inputs``. With none (the default) the probability is always
        0.5.
    ceiling, floor : float, optional
        Probability of being ON for a preferred pattern and for the opposite of
        one. Default 1 and 0.
    inputs : Sequence[int], optional
        Indices of the units it reads. By default, those with a nonzero weight to
        it, in index order.
    **kwargs : Any
        Ignored.

    Raises
    ------
    ValueError
        If a pattern does not have one state for each input.
    """
    ins = _ordered_inputs(element, weights, inputs)
    preferred = _pattern_set("gabor", preferred_states, len(ins))
    anti = frozenset(tuple(int(1 - s) for s in p) for p in preferred)
    present = tuple(state[i] for i in ins)
    if present in preferred:
        return ceiling
    if present in anti:
        return floor
    return 0.5


def copy_gate(element, weights, state, *, floor=0.0, ceiling=1.0, inputs=None, **kwargs):
    """Return the probability that a unit that copies its one input is ON.

    It is ``ceiling`` when the input is ON and ``floor`` when it is OFF.

    Parameters
    ----------
    element : int
        Index of the unit.
    weights : numpy.ndarray
        Weight matrix; ``weights[i, j]`` is the weight from unit ``i`` to unit
        ``j``.
    state : Sequence[int]
        Current state of every unit in the substrate, 0 or 1.
    floor, ceiling : float, optional
        Lowest and highest probability. Default 0 and 1.
    inputs : Sequence[int], optional
        Indices of the units it reads. By default, those with a nonzero weight to
        it, in index order.
    **kwargs : Any
        Ignored.

    Raises
    ------
    ValueError
        If the unit does not have exactly one input.
    """
    ins = _ordered_inputs(element, weights, inputs)
    _require_input_count("copy", ins, 1)
    return ceiling if state[ins[0]] == 1 else floor


def and_gate(element, weights, state, *, floor=0.0, ceiling=1.0, inputs=None, **kwargs):
    """Return the probability that an AND gate is ON.

    It is ``ceiling`` when all inputs are ON, or if there are none, and ``floor``
    otherwise.

    Parameters
    ----------
    element : int
        Index of the unit.
    weights : numpy.ndarray
        Weight matrix; ``weights[i, j]`` is the weight from unit ``i`` to unit
        ``j``.
    state : Sequence[int]
        Current state of every unit in the substrate, 0 or 1.
    floor, ceiling : float, optional
        Lowest and highest probability. Default 0 and 1.
    inputs : Sequence[int], optional
        Indices of the units it reads. By default, those with a nonzero weight to
        it, in index order.
    **kwargs : Any
        Ignored.
    """
    ins = _ordered_inputs(element, weights, inputs)
    return ceiling if all(state[i] for i in ins) else floor


def or_gate(element, weights, state, *, floor=0.0, ceiling=1.0, inputs=None, **kwargs):
    """Return the probability that an OR gate is ON.

    It is ``ceiling`` when at least one input is ON and ``floor`` otherwise.

    Parameters
    ----------
    element : int
        Index of the unit.
    weights : numpy.ndarray
        Weight matrix; ``weights[i, j]`` is the weight from unit ``i`` to unit
        ``j``.
    state : Sequence[int]
        Current state of every unit in the substrate, 0 or 1.
    floor, ceiling : float, optional
        Lowest and highest probability. Default 0 and 1.
    inputs : Sequence[int], optional
        Indices of the units it reads. By default, those with a nonzero weight to
        it, in index order.
    **kwargs : Any
        Ignored.
    """
    ins = _ordered_inputs(element, weights, inputs)
    return ceiling if any(state[i] for i in ins) else floor


def nand_gate(element, weights, state, *, floor=0.0, ceiling=1.0, inputs=None, **kwargs):
    """Return the probability that a NAND gate, the negation of an AND gate, is ON.

    It is ``ceiling`` when at least one input is OFF and ``floor`` otherwise.

    Parameters
    ----------
    element : int
        Index of the unit.
    weights : numpy.ndarray
        Weight matrix; ``weights[i, j]`` is the weight from unit ``i`` to unit
        ``j``.
    state : Sequence[int]
        Current state of every unit in the substrate, 0 or 1.
    floor, ceiling : float, optional
        Lowest and highest probability. Default 0 and 1.
    inputs : Sequence[int], optional
        Indices of the units it reads. By default, those with a nonzero weight to
        it, in index order.
    **kwargs : Any
        Ignored.
    """
    ins = _ordered_inputs(element, weights, inputs)
    return ceiling if not all(state[i] for i in ins) else floor


def nor_gate(element, weights, state, *, floor=0.0, ceiling=1.0, inputs=None, **kwargs):
    """Return the probability that a NOR gate, the negation of an OR gate, is ON.

    It is ``ceiling`` when no input is ON and ``floor`` otherwise.

    Parameters
    ----------
    element : int
        Index of the unit.
    weights : numpy.ndarray
        Weight matrix; ``weights[i, j]`` is the weight from unit ``i`` to unit
        ``j``.
    state : Sequence[int]
        Current state of every unit in the substrate, 0 or 1.
    floor, ceiling : float, optional
        Lowest and highest probability. Default 0 and 1.
    inputs : Sequence[int], optional
        Indices of the units it reads. By default, those with a nonzero weight to
        it, in index order.
    **kwargs : Any
        Ignored.
    """
    ins = _ordered_inputs(element, weights, inputs)
    return ceiling if not any(state[i] for i in ins) else floor


def parity_gate(
    element, weights, state, *, floor=0.0, ceiling=1.0, inputs=None, **kwargs
):
    """Return the probability that a parity gate is ON.

    It is ``ceiling`` when an odd number of inputs are ON and ``floor`` otherwise. With
    two inputs, this is an XOR gate.

    Parameters
    ----------
    element : int
        Index of the unit.
    weights : numpy.ndarray
        Weight matrix; ``weights[i, j]`` is the weight from unit ``i`` to unit
        ``j``.
    state : Sequence[int]
        Current state of every unit in the substrate, 0 or 1.
    floor, ceiling : float, optional
        Lowest and highest probability. Default 0 and 1.
    inputs : Sequence[int], optional
        Indices of the units it reads. By default, those with a nonzero weight to
        it, in index order.
    **kwargs : Any
        Ignored.
    """
    ins = _ordered_inputs(element, weights, inputs)
    return ceiling if sum(state[i] for i in ins) % 2 == 1 else floor


def nparity_gate(
    element, weights, state, *, floor=0.0, ceiling=1.0, inputs=None, **kwargs
):
    """Return the probability that the negation of a parity gate is ON.

    It is ``ceiling`` when an even number of inputs, or none, are ON, and ``floor``
    otherwise.

    Parameters
    ----------
    element : int
        Index of the unit.
    weights : numpy.ndarray
        Weight matrix; ``weights[i, j]`` is the weight from unit ``i`` to unit
        ``j``.
    state : Sequence[int]
        Current state of every unit in the substrate, 0 or 1.
    floor, ceiling : float, optional
        Lowest and highest probability. Default 0 and 1.
    inputs : Sequence[int], optional
        Indices of the units it reads. By default, those with a nonzero weight to
        it, in index order.
    **kwargs : Any
        Ignored.
    """
    ins = _ordered_inputs(element, weights, inputs)
    return ceiling if sum(state[i] for i in ins) % 2 == 0 else floor


def xor_gate(element, weights, state, *, floor=0.0, ceiling=1.0, inputs=None, **kwargs):
    """Return the probability that an XOR gate with two inputs is ON.

    It is ``ceiling`` when exactly one input is ON and ``floor`` otherwise. For more
    inputs, use :func:`parity_gate`, which is ON when an odd number of inputs are ON.

    Parameters
    ----------
    element : int
        Index of the unit.
    weights : numpy.ndarray
        Weight matrix; ``weights[i, j]`` is the weight from unit ``i`` to unit
        ``j``.
    state : Sequence[int]
        Current state of every unit in the substrate, 0 or 1.
    floor, ceiling : float, optional
        Lowest and highest probability. Default 0 and 1.
    inputs : Sequence[int], optional
        Indices of the units it reads. By default, those with a nonzero weight to
        it, in index order.
    **kwargs : Any
        Ignored.

    Raises
    ------
    ValueError
        If the unit does not have exactly two inputs.
    """
    ins = _ordered_inputs(element, weights, inputs)
    _require_input_count("xor", ins, 2)
    present = (state[ins[0]], state[ins[1]])
    return ceiling if present in {(0, 1), (1, 0)} else floor


def democracy(element, weights, state, *, floor=0.0, ceiling=1.0, inputs=None, **kwargs):
    """Return a probability equal to the fraction of the inputs that are ON.

    The fraction is rescaled to the range from ``floor`` to ``ceiling``:

    ``floor + (ceiling − floor) · (Σᵢ sᵢ) / n``

    for ``n`` inputs with states ``sᵢ`` (0 or 1).

    Parameters
    ----------
    element : int
        Index of the unit.
    weights : numpy.ndarray
        Weight matrix; ``weights[i, j]`` is the weight from unit ``i`` to unit
        ``j``.
    state : Sequence[int]
        Current state of every unit in the substrate, 0 or 1.
    floor, ceiling : float, optional
        Lowest and highest probability. Default 0 and 1.
    inputs : Sequence[int], optional
        Indices of the units it reads. By default, those with a nonzero weight to
        it, in index order.
    **kwargs : Any
        Ignored.

    Raises
    ------
    ValueError
        If the unit does not have at least one input.
    """
    ins = _ordered_inputs(element, weights, inputs)
    _require_input_count("democracy", ins, 1, at_least=True)
    avg_vote = sum(state[i] for i in ins) / len(ins)
    return avg_vote * (ceiling - floor) + floor


def majority(element, weights, state, *, floor=0.0, ceiling=1.0, inputs=None, **kwargs):
    """Return the probability that a unit that follows most of its inputs is ON.

    It is ``ceiling`` when more than half of the inputs are ON and ``floor``
    otherwise, including when exactly half are ON.

    Parameters
    ----------
    element : int
        Index of the unit.
    weights : numpy.ndarray
        Weight matrix; ``weights[i, j]`` is the weight from unit ``i`` to unit
        ``j``.
    state : Sequence[int]
        Current state of every unit in the substrate, 0 or 1.
    floor, ceiling : float, optional
        Lowest and highest probability. Default 0 and 1.
    inputs : Sequence[int], optional
        Indices of the units it reads. By default, those with a nonzero weight to
        it, in index order.
    **kwargs : Any
        Ignored.

    Raises
    ------
    ValueError
        If the unit does not have at least one input.
    """
    ins = _ordered_inputs(element, weights, inputs)
    _require_input_count("majority", ins, 1, at_least=True)
    avg_vote = round(sum(state[i] for i in ins) / len(ins))
    return avg_vote * (ceiling - floor) + floor


def weighted_mean(
    element,
    weights,
    state,
    *,
    floor=0.0,
    ceiling=1.0,
    inputs=None,
    input_weights=None,
    **kwargs,
):
    """Return a probability that varies linearly with the unit's weighted input.

    The probability is

    ``floor + (ceiling − floor) · (1/2 + (Σᵢ wᵢ xᵢ) / (2n))``,

    where ``n`` is the number of inputs, ``xᵢ`` the state of input ``i`` as −1 or +1,
    and ``wᵢ`` its weight divided by the sum of the weights. If the weights sum to 0,
    the probability is ``floor``.

    Parameters
    ----------
    element : int
        Index of the unit.
    weights : numpy.ndarray
        Weight matrix; ``weights[i, j]`` is the weight from unit ``i`` to unit
        ``j``.
    state : Sequence[int]
        Current state of every unit in the substrate, 0 or 1.
    floor, ceiling : float, optional
        Lowest and highest probability. Default 0 and 1.
    inputs : Sequence[int], optional
        Indices of the units it reads. By default, those with a nonzero weight to
        it, in index order.
    input_weights : Sequence[float], optional
        One weight per input, in the order of ``inputs``. By default, the unit's
        column of ``weights``.
    **kwargs : Any
        Ignored.

    Notes
    -----
    Despite the name, the term in parentheses is the weighted mean of the input
    states only when there is one input. Because of the factor ``1/n`` it stays
    within ``1/(2n)`` of 1/2 when no weight is negative, so the probability varies
    less the more inputs there are. Weights of mixed sign can give a value outside
    the range from ``floor`` to ``ceiling``.
    """
    ins = _ordered_inputs(element, weights, inputs)
    w = _input_weights("weighted_mean", element, weights, ins, input_weights)
    total = np.sum(w)
    if total == 0:
        return floor
    w = w / total
    n = len(ins)
    wm = sum((1 + wi * (state[i] * 2 - 1)) / 2 for wi, i in zip(w, ins, strict=True)) / n
    return wm * (ceiling - floor) + floor


def mismatch_corrector(
    element, weights, state, *, floor=0.0, ceiling=1.0, bias=0.0, inputs=None, **kwargs
):
    """Return the probability that a unit that corrects a mismatch with its input is ON.

    When the unit and its one input are in different states, the unit copies the
    input: the probability is ``ceiling`` if the input is ON and ``floor`` if it is
    OFF. When they are in the same state, the probability is ``0.5 − z · bias / 2``,
    where ``z`` is that state as −1 or +1.

    The unit reads its own state, so it must be connected to itself.

    Parameters
    ----------
    element : int
        Index of the unit.
    weights : numpy.ndarray
        Weight matrix; ``weights[i, j]`` is the weight from unit ``i`` to unit
        ``j``.
    state : Sequence[int]
        Current state of every unit in the substrate, 0 or 1.
    floor, ceiling : float, optional
        Probability of being ON when only the unit is ON and when only the input
        is ON. Default 0 and 1.
    bias : float, optional
        How strongly the unit tends to leave the state it shares with its input,
        from 0 (the default, ON and OFF equally likely) to 1 (always). A negative
        value favors keeping it.
    inputs : Sequence[int], optional
        Indices of the units it reads. By default, those with a nonzero weight to
        it, in index order.
    **kwargs : Any
        Ignored.

    Raises
    ------
    ValueError
        If the unit does not have exactly one input.
    """
    ins = _ordered_inputs(element, weights, inputs)
    _require_input_count("mismatch_corrector", ins, 1)
    unit_state = state[element]
    input_state = state[ins[0]]
    if unit_state == input_state:
        return 0.5 - (unit_state * 2 - 1) * bias * 0.5
    return ceiling if input_state == 1 else floor


def modulated_sigmoid(
    element,
    weights,
    state,
    *,
    input_weights,
    modulation,
    floor=0.0,
    ceiling=1.0,
    determinism=2.0,
    threshold=0.0,
    inputs=None,
    **kwargs,
):
    """Return the probability that a logistic unit with a modulated threshold is ON.

    Modulators are inputs that shift the threshold and the slope of the logistic
    function instead of adding to the weighted input. The direction of the shift
    depends on the unit's own state. The probability is

    ``ceiling · (floor + (1 − floor) · σ(k · (Σᵢ wᵢ sᵢ − θ)))``, with

    ``θ = threshold + z · m · modulation["threshold"]`` and

    ``k = determinism + z · m · modulation["determinism"]``,

    where ``sᵢ`` and ``wᵢ`` are the state (0 or 1) and the weight of each input that is
    not a modulator, ``m`` is the number of modulators that are ON, ``z`` is the
    unit's own state as −1 or +1, and ``σ`` is the logistic function.

    The unit reads its own state, so it must be connected to itself.

    Parameters
    ----------
    element : int
        Index of the unit.
    weights : numpy.ndarray
        Weight matrix; ``weights[i, j]`` is the weight from unit ``i`` to unit
        ``j``.
    state : Sequence[int]
        Current state of every unit in the substrate, 0 or 1.
    input_weights : Sequence[float]
        One weight for each input that is not a modulator, in the order of
        ``inputs``.
    modulation : Mapping
        A dict with ``"modulator"``, the indices of the modulators (a tuple), and
        ``"threshold"`` and ``"determinism"``, how much each modulator that is ON
        shifts the threshold and the slope.
    floor, ceiling : float, optional
        The probability lies between ``ceiling · floor`` and ``ceiling``. Default 0
        and 1.
    determinism : float, optional
        Slope of the logistic function when no modulator is ON. Default 2.
    threshold : float, optional
        Threshold when no modulator is ON. Default 0.
    inputs : Sequence[int], optional
        Indices of the units it reads, with or without the modulators. By
        default, those with a nonzero weight to it, in index order.
    **kwargs : Any
        Ignored.
    """
    modulator = tuple(modulation["modulator"])
    ins = _ordered_inputs(element, weights, inputs)
    true_inputs = [i for i in ins if i not in modulator]
    _check_weight_count(
        "modulated_sigmoid",
        len(true_inputs),
        input_weights,
        "inputs that are not modulators",
    )
    total_input = sum(
        state[i] * w for i, w in zip(true_inputs, input_weights, strict=True)
    )
    mods_on = sum(state[i] for i in modulator)
    unit_state = state[element] * 2 - 1
    new_threshold = threshold + unit_state * mods_on * modulation["threshold"]
    new_determinism = determinism + unit_state * mods_on * modulation["determinism"]
    return ceiling * (
        floor + (1 - floor) * _logistic(total_input, new_determinism, new_threshold)
    )


def stabilized_sigmoid(
    element,
    weights,
    state,
    *,
    input_weights,
    determinism,
    threshold,
    modulation,
    floor=0.0,
    ceiling=1.0,
    inputs=None,
    **kwargs,
):
    """Return the probability that a logistic unit stabilized by modulators is ON.

    Modulators are inputs that change the threshold and the slope of the logistic
    function instead of adding to the weighted input. They move the threshold in
    favor of the unit's current state, and multiply the slope if the unit is ON or
    divide it if the unit is OFF. The probability is

    ``ceiling · (floor + (1 − floor) · σ(k · (Σᵢ wᵢ sᵢ − θ)))``, with

    ``θ = threshold − z · m · modulation["threshold"]`` and

    ``k = determinism · (m · modulation["determinism"])ᶻ``,

    where ``sᵢ`` and ``wᵢ`` are the state (0 or 1) and the weight of each input that is
    not a modulator, ``z`` is the unit's own state as −1 or +1, and ``σ`` is the
    logistic function. ``m`` is the number of modulators that are ON, or
    ``1 / modulation["selectivity"]`` when none is.

    The unit reads its own state, so it must be connected to itself.

    Parameters
    ----------
    element : int
        Index of the unit.
    weights : numpy.ndarray
        Weight matrix; ``weights[i, j]`` is the weight from unit ``i`` to unit
        ``j``.
    state : Sequence[int]
        Current state of every unit in the substrate, 0 or 1.
    input_weights : Sequence[float]
        One weight for each input that is not a modulator, in the order of
        ``inputs``.
    determinism : float
        Slope of the logistic function before modulation.
    threshold : float
        Threshold before modulation.
    modulation : Mapping
        A dict with ``"modulator"``, the indices of the modulators (a tuple);
        ``"threshold"`` and ``"determinism"``, how strongly each modulator that
        is ON changes the threshold and the slope (a ``"determinism"`` of 0 leaves
        the slope unchanged); and ``"selectivity"``, a positive number that sets
        the effect of having no modulator ON.
    floor, ceiling : float, optional
        The probability lies between ``ceiling · floor`` and ``ceiling``. Default 0
        and 1.
    inputs : Sequence[int], optional
        Indices of the units it reads, with or without the modulators. By
        default, those with a nonzero weight to it, in index order.
    **kwargs : Any
        Ignored.

    Raises
    ------
    ValueError
        If ``modulation["selectivity"]`` is not positive.

    Notes
    -----
    This mechanism differs from the one of the same name in ``substrate_modeler``,
    which exchanges the roles of the inputs and the modulators.
    """
    modulator = tuple(modulation["modulator"])
    ins = _ordered_inputs(element, weights, inputs)
    true_inputs = [i for i in ins if i not in modulator]
    _check_weight_count(
        "stabilized_sigmoid",
        len(true_inputs),
        input_weights,
        "inputs that are not modulators",
    )
    total_input = sum(
        state[i] * w for i, w in zip(true_inputs, input_weights, strict=True)
    )
    selectivity = modulation["selectivity"]
    if selectivity <= 0:
        raise ValueError(
            "stabilized_sigmoid requires modulation['selectivity'] > 0; "
            f"got {selectivity}"
        )
    mods_on = sum(state[i] for i in modulator)
    if mods_on == 0:
        mods_on = 1 / selectivity
    ising_state = state[element] * 2 - 1
    new_threshold = threshold - ising_state * mods_on * modulation["threshold"]
    if mods_on == 0 or modulation["determinism"] == 0:
        new_determinism = determinism
    else:
        new_determinism = determinism * float(mods_on * modulation["determinism"]) ** (
            ising_state
        )
    return ceiling * (
        floor + (1 - floor) * _logistic(total_input, new_determinism, new_threshold)
    )


def biased_sigmoid(
    element,
    weights,
    state,
    *,
    input_weights,
    floor=0.0,
    ceiling=1.0,
    determinism=2.0,
    threshold=0.0,
    inputs=None,
    **kwargs,
):
    """Return the probability that a logistic unit biased by its last input is ON.

    The last of ``inputs`` is the bias unit, and the last of ``input_weights`` is the
    bias factor ``b``. The other inputs, with states ``sᵢ`` (0 or 1), give the
    probability

    ``p = ceiling · (floor + (1 − floor) · σ(determinism · (Σᵢ wᵢ sᵢ − threshold)))``,

    where ``σ`` is the logistic function. The result is ``p / b`` if the bias unit is
    OFF and ``1 − (1 − p) / b`` if it is ON, so a larger factor brings the unit closer
    to the state of the bias unit.

    Parameters
    ----------
    element : int
        Index of the unit.
    weights : numpy.ndarray
        Weight matrix; ``weights[i, j]`` is the weight from unit ``i`` to unit
        ``j``.
    state : Sequence[int]
        Current state of every unit in the substrate, 0 or 1.
    input_weights : Sequence[float]
        One weight for each input but the last, in the order of ``inputs``, and
        then the bias factor, which is at least 1.
    floor, ceiling : float, optional
        ``p`` lies between ``ceiling · floor`` and ``ceiling``. Default 0 and 1.
    determinism : float, optional
        Slope of the logistic function. Default 2.
    threshold : float, optional
        Weighted input at which ``σ`` is 1/2. Default 0.
    inputs : Sequence[int], optional
        Indices of the units it reads. By default, those with a nonzero weight to
        it, in index order.
    **kwargs : Any
        Ignored.

    Raises
    ------
    ValueError
        If the unit has no input, if ``input_weights`` does not have one entry per
        input, or if the bias factor is less than 1.
    """
    ins = _ordered_inputs(element, weights, inputs)
    _require_input_count("biased_sigmoid", ins, 1, at_least=True)
    _check_weight_count("biased_sigmoid", len(ins), input_weights)
    bias_index = ins[-1]
    true_inputs = ins[:-1]
    true_weights = input_weights[:-1]
    bias_factor = input_weights[-1]
    if bias_factor < 1:
        raise ValueError(
            f"biased_sigmoid requires bias_factor >= 1 so probabilities stay in [0, 1]; "
            f"got {bias_factor}"
        )
    total_input = sum(
        state[i] * w for i, w in zip(true_inputs, true_weights, strict=True)
    )
    y = ceiling * (floor + (1 - floor) * _logistic(total_input, determinism, threshold))
    if state[bias_index] == 0:
        return y / bias_factor
    return 1 - (1 - y) / bias_factor


# Mechanisms that read the unit's own state, so the unit is connected to itself.
STATE_DEPENDENT = frozenset(
    {
        "resonator",
        "mismatch_corrector",
        "mismatch_pattern_detector",
        "modulated_sigmoid",
        "stabilized_sigmoid",
    }
)
"""Names of the mechanisms that read the unit's own current state."""

# Mechanisms that weight their inputs and take ``input_weights``; the rest read
# only which units their inputs are.
WEIGHTED = frozenset(
    {
        "sigmoid",
        "resonator",
        "weighted_mean",
        "modulated_sigmoid",
        "stabilized_sigmoid",
        "biased_sigmoid",
    }
)
"""Names of the mechanisms that take ``input_weights``, one weight per input."""

MECHANISMS = {
    "sigmoid": sigmoid,
    "resonator": resonator,
    "sor": sor_gate,
    "mismatch_pattern_detector": mismatch_pattern_detector,
    "gabor": gabor_gate,
    "copy": copy_gate,
    "and": and_gate,
    "or": or_gate,
    "nand": nand_gate,
    "nor": nor_gate,
    "xor": xor_gate,
    "parity": parity_gate,
    "nparity": nparity_gate,
    "democracy": democracy,
    "majority": majority,
    "weighted_mean": weighted_mean,
    "mismatch_corrector": mismatch_corrector,
    "modulated_sigmoid": modulated_sigmoid,
    "stabilized_sigmoid": stabilized_sigmoid,
    "biased_sigmoid": biased_sigmoid,
}
"""The mechanisms by name, as :func:`~pyphi.substrate_generator.create_substrate` takes
them.
"""
