# substrate_generator/mechanisms.py
"""Library of unit mechanisms ported from Bjørn Juel's ``substrate_modeler``.

Each mechanism is a unit function with the signature
``f(element, weights, state, **params) -> float`` returning the probability that
``element`` is ON at the next step, given the substrate ``state`` at the current
step. This is the contract consumed by :func:`pyphi.substrate_generator.build_tpm`
(it is called once per from-state), so the assembled substrate TPM equals the
``dynamic_tpm`` of the ``substrate_modeler`` library, in which the present state
equals the past state.

State-dependent mechanisms (:data:`STATE_DEPENDENT`: :func:`resonator`,
:func:`mismatch_corrector`, :func:`mismatch_pattern_detector`,
:func:`stabilized_sigmoid` and :func:`modulated_sigmoid`) read the unit's own
current state, ``state[element]``. The unit therefore has a connection to
itself, which the connectivity matrix must include;
:func:`pyphi.substrate_generator.create_substrate` adds it automatically.

Weighted mechanisms (:data:`WEIGHTED`) take one weight per input. Given
``input_weights``, a mechanism uses exactly those, paired with its ``inputs``
in order, so the sub-mechanisms of a composite unit keep separate weights even
when they read the same input. :func:`sigmoid`, :func:`resonator` and
:func:`weighted_mean` fall back to the element's column of the weight matrix
when ``input_weights`` is not given.

``floor`` and ``ceiling`` do not mean the same thing in every mechanism; each
docstring states the formula it uses.

``resonator`` realizes the state-dependent coupling of the matching paper
(Mayner, Juel & Tononi), whose default ``weight_scale_mapping`` is the coupling
factor ``g(I_j, s_k)`` of that paper's appendix.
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


def _pattern_set(patterns) -> frozenset[tuple[int, ...]]:
    """Normalize an iterable of binary patterns into a ``frozenset`` of tuples."""
    if isinstance(patterns, frozenset):
        return patterns
    return frozenset(tuple(p) for p in patterns)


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
        The mechanism's parameters; ``modulation`` is read for the modulated
        mechanisms.

    Returns
    -------
    tuple[int, str]
        The number of weights, and a description of what they are paired
        with. :func:`modulated_sigmoid` and :func:`stabilized_sigmoid` take
        one weight per input that is not a modulator; :func:`biased_sigmoid`
        takes one per input, the last being the bias factor; the others take
        one per input.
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
    """Logistic activation of the weighted input.

    The probability that the unit is ON at the next step is
    ``floor + (ceiling − floor) · y`` with
    ``y = σ(determinism · (Σ_i w_i s_i − threshold))``, where the inputs
    ``s_i`` are the unit's current input states (mapped to ±1 when ``ising``
    is True) and ``w_i`` their weights: ``input_weights`` when given, paired
    with ``inputs`` in order, and otherwise the element's column of the weight
    matrix. ``determinism`` is the slope ``k`` of the logistic unit in
    Albantakis et al. (2023, Eq. 60) and Marshall et al. (2023, Eq. 2): larger
    values make the unit more deterministic, and the logistic saturates at
    exactly 0 and 1. The output lies in ``[floor, ceiling]``.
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
    """State-dependent endorsement: every input pushes the unit toward the
    unit's own current state, with a strength that depends on both states.

    With ``s = ±1`` the unit's own spin, input ``j`` in state ``I_j``
    contributes ``s · g(s, I_j) · w_j`` to the argument of the logistic, where
    ``g`` is ``weight_scale_mapping``, keyed by ``(unit_state, input_state)``,
    and ``w_j`` is the input's weight (``input_weights`` when given, paired
    with ``inputs`` in order, and otherwise the element's column of the weight
    matrix). With positive weights an input never opposes the unit's current
    state; it supports that state strongly or weakly. Under the default
    mapping an ON unit is supported with factor 1.5 by an ON input and 0.5 by
    an OFF input, and an OFF unit with factor 1.0 by an OFF input and 0.75 by
    an ON input.

    The output is ``floor + (ceiling − floor) · y``, in ``[floor, ceiling]``,
    where ``y`` is the logistic of the summed contributions.

    The unit reads ``state[element]``, so it has a connection to itself.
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
    selectivity=2.0,
    inputs=None,
    **kwargs,
):
    """Selective-OR detector: ON with probability ``ceiling`` iff the input
    pattern is one of ``pattern_selection``, otherwise OFF.

    The probability for an input pattern outside ``pattern_selection`` is
    exactly 0, whatever ``floor`` is: ``floor`` and ``selectivity``
    parameterize entries of the original per-unit TPM that the present=past
    substrate TPM never reads, and are accepted for signature parity only. A
    detector that is ON with a small nonzero probability off-pattern cannot be
    built with this mechanism.
    """
    patterns = _pattern_set(pattern_selection)
    ins = _ordered_inputs(element, weights, inputs)
    present = tuple(state[i] for i in ins)
    return ceiling if present in patterns else 0.0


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
    """Pattern detector that responds strongly to *mismatched* inputs: weakly
    coupled to inputs matching its current state, strongly to unexpected ones.

    An OFF unit turns ON with probability ``ceiling`` on a pattern and
    ``0.5 − (0.5 − floor) / selectivity`` otherwise; an ON unit stays ON with
    probability ``0.5 + (ceiling − 0.5) / selectivity`` on a pattern and
    ``floor`` otherwise. A ``selectivity`` that is not above 1 is replaced by
    its reciprocal.

    The unit reads ``state[element]``, so it has a connection to itself.
    """
    if selectivity <= 0:
        raise ValueError(
            f"mismatch_pattern_detector requires selectivity > 0; got {selectivity}"
        )
    if not selectivity > 1:
        selectivity = 1 / selectivity
    patterns = _pattern_set(pattern_selection)
    ins = _ordered_inputs(element, weights, inputs)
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
    """Gabor-like detector: ``ceiling`` on a preferred input pattern,
    ``floor`` on its complement (anti-pattern), and ``0.5`` otherwise.
    """
    preferred = _pattern_set(preferred_states)
    anti = frozenset(tuple(int(1 - s) for s in p) for p in preferred)
    ins = _ordered_inputs(element, weights, inputs)
    present = tuple(state[i] for i in ins)
    if present in preferred:
        return ceiling
    if present in anti:
        return floor
    return 0.5


def copy_gate(element, weights, state, *, floor=0.0, ceiling=1.0, inputs=None, **kwargs):
    """Single-input copy: output follows the input."""
    ins = _ordered_inputs(element, weights, inputs)
    _require_input_count("copy", ins, 1)
    return ceiling if state[ins[0]] == 1 else floor


def and_gate(element, weights, state, *, floor=0.0, ceiling=1.0, inputs=None, **kwargs):
    """Two-input AND truth table (``ceiling`` only when both inputs are ON)."""
    ins = _ordered_inputs(element, weights, inputs)
    _require_input_count("and", ins, 2)
    present = (state[ins[0]], state[ins[1]])
    return ceiling if present == (1, 1) else floor


def or_gate(element, weights, state, *, floor=0.0, ceiling=1.0, inputs=None, **kwargs):
    """Two-input OR truth table (``floor`` only when both inputs are OFF)."""
    ins = _ordered_inputs(element, weights, inputs)
    _require_input_count("or", ins, 2)
    present = (state[ins[0]], state[ins[1]])
    return floor if present == (0, 0) else ceiling


def xor_gate(element, weights, state, *, floor=0.0, ceiling=1.0, inputs=None, **kwargs):
    """Two-input XOR truth table (``ceiling`` iff the inputs differ)."""
    ins = _ordered_inputs(element, weights, inputs)
    _require_input_count("xor", ins, 2)
    present = (state[ins[0]], state[ins[1]])
    return ceiling if present in {(0, 1), (1, 0)} else floor


def democracy(element, weights, state, *, floor=0.0, ceiling=1.0, inputs=None, **kwargs):
    """Activation equal to the mean of the (binary) input states."""
    ins = _ordered_inputs(element, weights, inputs)
    _require_input_count("democracy", ins, 1, at_least=True)
    avg_vote = sum(state[i] for i in ins) / len(ins)
    return avg_vote * (ceiling - floor) + floor


def majority(element, weights, state, *, floor=0.0, ceiling=1.0, inputs=None, **kwargs):
    """Activation equal to the rounded mean of the (binary) input states."""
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
    """Activation that moves away from 0.5 with the weighted input spins.

    With the ``n`` input weights normalized to sum to 1 and input spins
    ``σ_i = 2 s_i − 1``, the activation before rescaling is

    ``y = (1/n) Σ_i (1 + w_i σ_i) / 2 = 1/2 + (Σ_i w_i σ_i) / (2n)``,

    and the output is ``floor + (ceiling − floor) · y``. The weights are
    ``input_weights`` when given, paired with ``inputs`` in order, and
    otherwise the element's column of the weight matrix. If they sum to zero
    the output is ``floor``.

    Notes
    -----
    Despite the name, ``y`` is not the weighted mean of the input states,
    ``Σ_i w_i s_i = 1/2 + (Σ_i w_i σ_i) / 2``, which spans ``[0, 1]``: the
    extra factor ``1/n`` confines ``y`` to
    ``[1/2 − 1/(2n), 1/2 + 1/(2n)]`` for non-negative weights, and the two
    agree only for a single input. The formula is that of the
    ``substrate_modeler`` library. Weights of mixed sign can take ``y``
    outside ``[0, 1]``.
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
    """Single-input corrector: when the unit and its input match, it relaxes
    toward 0.5 (biased by ``bias``); when they mismatch, it copies the input.

    ``floor`` and ``ceiling`` apply only on a mismatch: the output is then
    ``ceiling`` for an ON input and ``floor`` for an OFF input. On a match it
    is ``0.5 − (2s − 1) · bias / 2`` for unit state ``s``, whatever ``floor``
    and ``ceiling`` are.

    The unit reads ``state[element]``, so it has a connection to itself.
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
    """Sigmoid whose threshold and determinism are shifted by the number of
    active modulator inputs, scaled by the unit's own (Ising) state.

    ``modulation`` is ``{'modulator': tuple(indices), 'threshold': float,
    'determinism': float}``. The inputs that are not modulators drive the
    sigmoid, and ``input_weights`` holds one weight for each of them, in the
    order they appear in ``inputs``; the modulators may stand anywhere in
    ``inputs``.

    The output is ``ceiling · (floor + (1 − floor) · y)``, in
    ``[ceiling · floor, ceiling]``, where ``y`` is the logistic.

    The unit reads ``state[element]``, so it has a connection to itself.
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
    """Sigmoid whose modulators stabilize the unit's current state, more
    strongly the more modulators are active.

    ``modulation`` is ``{'modulator': tuple(indices), 'threshold': float,
    'determinism': float, 'selectivity': float}``. The unit reads
    ``state[element]``, so it has a connection to itself.

    The modulator inputs are exactly ``modulation['modulator']``; the remaining
    inputs drive the sigmoid, and ``input_weights`` holds one weight for each
    of them, in the order they appear in ``inputs``. Results differ from the
    ``substrate_modeler`` library for this mechanism, which treated the input
    and modulator axes in swapped order.

    The output is ``ceiling · (floor + (1 − floor) · y)``, in
    ``[ceiling · floor, ceiling]``, where ``y`` is the logistic.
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
    """Sigmoid biased toward the last input unit's state: when the bias unit is
    OFF the activation is divided by the bias factor; when ON, the inactivation
    is divided by it. The bias unit is the last of ``inputs``; the bias factor
    is the last of ``input_weights``, which therefore has one entry per input.

    Before the bias is applied the activation is
    ``ceiling · (floor + (1 − floor) · y)``, in ``[ceiling · floor, ceiling]``,
    where ``y`` is the logistic of the other inputs.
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

MECHANISMS = {
    "sigmoid": sigmoid,
    "resonator": resonator,
    "sor": sor_gate,
    "mismatch_pattern_detector": mismatch_pattern_detector,
    "gabor": gabor_gate,
    "copy": copy_gate,
    "and": and_gate,
    "or": or_gate,
    "xor": xor_gate,
    "democracy": democracy,
    "majority": majority,
    "weighted_mean": weighted_mean,
    "mismatch_corrector": mismatch_corrector,
    "modulated_sigmoid": modulated_sigmoid,
    "stabilized_sigmoid": stabilized_sigmoid,
    "biased_sigmoid": biased_sigmoid,
}
