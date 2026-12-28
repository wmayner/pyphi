"""Systems on which the IIT 4.0 searches are compared, and an exact calculation of φ."""

import math
from decimal import Decimal
from decimal import localcontext
from fractions import Fraction

import numpy as np

from pyphi import Substrate
from pyphi import System
from pyphi import config
from pyphi import examples
from pyphi.conf import presets
from pyphi.cost import partition_sweep_count
from pyphi.direction import Direction
from pyphi.macro import MacroSystem
from pyphi.macro import MacroUnit
from pyphi.macro import blackbox
from pyphi.macro import coarse_grain
from pyphi.utils import powerset

SEED = 20261208


def random_substrate(seed, alphabets, density=1.0):
    """Return a substrate with positive random conditional probabilities."""
    rng = np.random.default_rng(seed)
    n = len(alphabets)
    cm = (rng.random((n, n)) < density).astype(int)
    for i in range(n):
        cm[i, (i + 1) % n] = 1
    factors = []
    for i, k in enumerate(alphabets):
        shape = [alphabets[j] if cm[j, i] else 1 for j in range(n)] + [k]
        table = rng.uniform(0.05, 1.0, size=shape)
        table = table / table.sum(axis=-1, keepdims=True)
        factors.append(np.broadcast_to(table, (*alphabets, k)).copy())
    space = tuple(tuple(range(k)) for k in alphabets)
    return Substrate(marginals=factors, state_space=space, cm=cm)


def rarely_off(n_units):
    """Return units that are nearly always ON, more so with every input that is ON.

    If they are OFF, many partitions tie. But P(OFF) is calculated as 1 - P(ON), so that
    only about ten of its digits are correct.
    """
    on = np.arange(1 << n_units)[:, None] >> np.arange(n_units) & 1
    off = 1e-6 * np.arange(1, n_units + 1) * 0.9 ** on.sum(axis=1, keepdims=True)
    return Substrate(1 - off)


def first_state(substrate):
    """Return the state in which every unit is in its first state."""
    return (0,) * len(substrate.factored_tpm.alphabet_sizes)


SYSTEMS = {
    "basic": (examples.basic_substrate(), (1, 0, 0), None),
    "basic_subset": (examples.basic_substrate(), (1, 0, 0), (0, 1)),
    "rule110": (examples.rule110_substrate(), (1, 0, 1), None),
    "binary": (random_substrate(1, (2, 2, 2), 0.7), None, None),
    "binary4": (random_substrate(2, (2, 2, 2, 2), 0.6), None, None),
    "near_tied_rivals": (random_substrate(0, (2, 2, 2, 2), 0.6), (1, 1, 1, 1), None),
    "rarely_off": (rarely_off(3), None, None),
    "uniform_k3": (random_substrate(300, (3, 3, 3), 0.8), None, None),
    "mixed_233": (random_substrate(400, (2, 3, 3), 1.0), None, None),
    "binary_with_background": (random_substrate(600, (2,) * 5, 0.7), None, (0, 1, 3)),
    "mixed_with_background": (
        random_substrate(700, (2, 3, 3, 2), 0.8),
        None,
        (1, 2, 3),
    ),
}
FAST = ("basic", "basic_subset", "rule110", "binary", "uniform_k3", "mixed_233")
WITH_BACKGROUND = ("binary_with_background", "mixed_with_background")


def build(name):
    """Return a new system, so that nothing is cached."""
    substrate, state, subset = SYSTEMS[name]
    return System(
        substrate, first_state(substrate) if state is None else state, subset=subset
    )


def macro_systems():
    """Return two systems of three macro units over the same six micro units."""
    substrate = random_substrate(SEED + 7, (2,) * 6, 0.7)
    state = first_state(substrate)
    both = [(0, 1), (2, 3), (4, 5)]
    averaged = [MacroUnit(units, 1, coarse_grain(2, {1, 2})) for units in both]
    boxed = [MacroUnit(units, 2, blackbox(2, 2, (0,))) for units in both]
    return {
        "coarse-grained": MacroSystem.from_micro(substrate, tuple(averaged), (state,)),
        "black-boxed": MacroSystem.from_micro(substrate, tuple(boxed), (state, state)),
    }


def settings(preset, shortcircuit, **more):
    """Return the options of a formalism, run without workers or progress bars."""
    return {
        **getattr(presets, preset),
        "shortcircuit_sia": shortcircuit,
        "progress_bars": False,
        "parallel": False,
        **more,
    }


def one_stronger_connection(n_units, *, self_connected):
    """Return noisy-OR units with equal connections, except for one that is stronger.

    A unit is certain to be OFF if none of its inputs is ON. Each input that is ON
    divides this probability by two, and the first unit divides that of the second by
    four.
    """
    exponent = np.ones((n_units, n_units), dtype=int)
    exponent[0, 1] = 2
    if not self_connected:
        np.fill_diagonal(exponent, 0)
    on = np.arange(1 << n_units)[:, None] >> np.arange(n_units) & 1
    return Substrate(1 - 2.0 ** -(on @ exponent))


def pairs(system, largest=None):
    """Yield every direction, mechanism and purview of a system.

    Pairs with more than ``largest`` partitions are left out.
    """
    for direction in Direction.both():
        for mechanism in powerset(system.unit_indices, nonempty=True):
            for purview in powerset(system.unit_indices, nonempty=True):
                count = partition_sweep_count(len(mechanism), len(purview))
                if largest is None or count <= largest:
                    yield direction, mechanism, purview


def _exact_marginals(system, direction, after):
    """Return the probability of each unit's state given the system's previous state.

    The background is accounted for as in Albantakis et al. (2023), Eqs. 3 and 4.
    ``after`` has the state of each unit in question. Every result is an array of
    fractions, with one axis for each unit of the substrate.
    """
    tpm = system.substrate.factored_tpm
    sizes = tpm.alphabet_sizes
    background = [u for u in range(len(sizes)) if u not in system.unit_indices]

    def probability(unit, state):
        factor = np.asarray(tpm.factor(unit))[..., state]
        fractions = np.vectorize(Fraction, otypes=[object])(factor.astype(object))
        return np.broadcast_to(fractions, sizes)

    conditioning = config.formalism.iit.background_conditioning
    if direction == Direction.CAUSE and conditioning == "CAUSAL_MARGINALIZATION":
        # How likely each previous state of the background is, given the current state.
        weight = math.prod(probability(u, x) for u, x in enumerate(system.state))
        weight = weight.sum(axis=tuple(system.unit_indices), keepdims=True)
        weight = weight / weight.sum()
        axes = tuple(background)
        return {
            unit: (probability(unit, state) * weight).sum(axis=axes, keepdims=True)
            for unit, state in after.items()
        }
    current = tuple(
        slice(system.state[u], system.state[u] + 1) if u in background else slice(None)
        for u in range(len(sizes))
    )
    return {unit: probability(unit, state)[current] for unit, state in after.items()}


def exact_factors(system, direction, mechanism, purview, state):
    """Return the probability of each target's state for each set of kept sources.

    These are the factors of the partitioned repertoires (Albantakis et al. 2023,
    Eqs. 16-21), as fractions computed from the stored probabilities. All severed units
    and all other units of the system are averaged over their states with equal weights.

    Returns
    -------
    list[list[Fraction]]
        One row for each target. Entry k belongs to the sources whose bits are set in k.
    """
    sources, targets = direction.order(mechanism, purview)
    state_of = dict(zip(purview, state, strict=True))
    current = {unit: system.state[unit] for unit in mechanism}
    before, after = direction.order(current, state_of)
    marginals = _exact_marginals(system, direction, after)
    table = []
    for target in targets:
        row = []
        for kept in range(1 << len(sources)):
            index = [slice(None)] * marginals[target].ndim
            for i, u in enumerate(sources):
                if kept >> i & 1:
                    index[u] = before[u]
            values = np.asarray(marginals[target][tuple(index)], dtype=object)
            row.append(values.sum() / Fraction(values.size))
        table.append(row)
    return table


def exact_phi(factors, kept, selectivity):
    """Return φ over the partition in which each target keeps these sources."""
    ratio = math.prod(
        (row[-1] / row[k] for row, k in zip(factors, kept, strict=True)),
        start=Fraction(1),
    )
    with localcontext(prec=60):
        value = Decimal(ratio.numerator) / Decimal(ratio.denominator)
        return float(value.ln() / Decimal(2).ln() * Decimal(selectivity))


def sample(candidates, count, seed=SEED):
    """Return at most ``count`` of the candidates, in their order."""
    if len(candidates) <= count:
        return candidates
    rng = np.random.default_rng(seed)
    chosen = rng.choice(len(candidates), size=count, replace=False)
    return [candidates[index] for index in sorted(chosen)]
