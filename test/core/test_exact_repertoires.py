"""Repertoires of small random systems, compared with exact fractions.

The reference follows the equations of Albantakis et al. (2023) and lists every state. It
shares no code with PyPhi. The probabilities range over many orders of magnitude, so an
error in a small one shows as a large relative error.
"""

import functools
import itertools
import math
from fractions import Fraction

import numpy as np
import pytest

from pyphi import Substrate
from pyphi import System
from pyphi import config
from pyphi.conf import presets
from pyphi.core import _mean_product
from pyphi.core import repertoire_algebra as ra
from pyphi.core.tpm import marginalization
from pyphi.direction import Direction
from pyphi.exceptions import StateUnreachableBackwardsError
from pyphi.models.partitions import EdgeCut

exactly = np.vectorize(lambda x: Fraction(float(x)), otypes=[object])


def states(units, sizes):
    """Each joint state of some units, as a dictionary."""
    for values in itertools.product(*(range(sizes[u]) for u in units)):
        yield dict(zip(units, values, strict=True))


class Reference:
    """The probabilities of a system in a state, with every input state listed."""

    def __init__(self, system):
        tpm = system.substrate.factored_tpm
        self.sizes, self.connected = tpm.alphabet_sizes, system.cm
        self.state, self.units = system.state, system.unit_indices
        self.parents = [tpm.parents(i) for i in range(tpm.n_units)]
        self.tables = [exactly(tpm.compact_factor(i)) for i in range(tpm.n_units)]
        self.outside = [u for u in range(tpm.n_units) if u not in self.units]
        # Eq. 4: the probability of each background state given the current state
        weights = [
            sum(self._observed({**w, **s}) for s in states(self.units, self.sizes))
            for w in states(self.outside, self.sizes)
        ]
        self.weights = [w / sum(weights) for w in weights]
        self._probability = functools.cache(self._probability)

    def _unit(self, i, value, inputs):
        return self.tables[i][(*(inputs[p] for p in self.parents[i]), value)]

    def _observed(self, inputs):
        return math.prod(
            self._unit(i, value, inputs) for i, value in enumerate(self.state)
        )

    def _probability(self, direction, i, value, given):
        """One unit's probability, with the inputs that are not given averaged out.

        An input whose connection is cut is averaged out too (Eqs. 18 and 28).
        """
        given = {u: s for u, s in given if self.connected[u, i]}
        free = [u for u in self.units if u not in given]
        if direction == Direction.EFFECT:  # Eq. 3
            background = [({u: self.state[u] for u in self.outside}, Fraction(1))]
        else:
            background = list(
                zip(states(self.outside, self.sizes), self.weights, strict=True)
            )
        total = sum(
            weight * self._unit(i, value, {**w, **given, **s})
            for w, weight in background
            for s in states(free, self.sizes)
        )
        return total / math.prod(self.sizes[u] for u in free)

    def forward(self, direction, targets, sources):
        """The probability of each target state (rows) given each source state."""
        given = [tuple(x.items()) for x in states(sources, self.sizes)]
        return [
            [
                math.prod(self._probability(direction, i, v, x) for i, v in y.items())
                for x in given
            ]
            for y in states(targets, self.sizes)
        ]

    def index(self, units):
        """The position of the current state in the list of the units' states."""
        return list(states(units, self.sizes)).index({u: self.state[u] for u in units})


def random_system(rng):
    """A system of one to three units in a substrate of two to four."""
    n = int(rng.integers(2, 5))
    sizes = [int(k) for k in rng.choice([2, 2, 3], n)]
    parents = [np.flatnonzero(rng.random(n) < 0.7).tolist() for _ in range(n)]
    tables = []
    for size, own in zip(sizes, parents, strict=True):
        table = 2.0 ** -rng.uniform(0, 40, (*(sizes[p] for p in own), size))
        largest = rng.integers(size, size=table.shape[:-1])[..., None]
        np.put_along_axis(table, largest, 0, axis=-1)
        table /= 2 * size
        np.put_along_axis(table, largest, 1 - table.sum(-1, keepdims=True), axis=-1)
        tables.append(table)
    substrate = Substrate.from_factors(tables, parents=parents)
    state = tuple(int(rng.integers(k)) for k in sizes)
    units = rng.choice(n, int(rng.integers(1, min(n, 3) + 1)), replace=False)
    return System(substrate, state, subset=tuple(sorted(units.tolist())))


def assert_close(got, want):
    """Compare each entry by its relative error."""
    got = exactly(np.ravel(got))
    want = np.ravel(np.array(want, dtype=object))
    assert got.shape == want.shape
    assert all(abs(x - y) <= y * Fraction(3e-15) for x, y in zip(got, want, strict=True))


def check_all_pairs(system):
    """Compare the repertoires of all mechanisms over all purviews."""
    reference = Reference(system)
    subsets = [
        units
        for k in range(1, len(system.unit_indices) + 1)
        for units in itertools.combinations(system.unit_indices, k)
    ]
    for mechanism, purview in itertools.product(subsets, subsets):
        now = reference.index(mechanism)
        cause = reference.forward(Direction.CAUSE, mechanism, purview)[now]
        effect = reference.forward(Direction.EFFECT, purview, mechanism)
        pair = system, mechanism, purview
        # Eqs. 30, 33, 29 and 31
        assert_close(ra.forward_cause_repertoire(*pair), cause)
        assert_close(ra.cause_repertoire(*pair), [p / sum(cause) for p in cause])
        assert_close(ra.effect_repertoire(*pair), [row[now] for row in effect])
        assert_close(
            ra.unconstrained_forward_effect_repertoire(*pair),
            [sum(row) / len(row) for row in effect],
        )


@pytest.mark.parametrize("small", [1, 2**12], ids=["one by one", "at once"])
@pytest.mark.parametrize("seed", range(2))
def test_repertoires_match_exact_fractions(monkeypatch, seed, small):
    """This holds with or without cut connections, and for both ways to sum a product."""
    monkeypatch.setattr(marginalization, "_SMALL_PRODUCT", small)
    monkeypatch.setattr(_mean_product, "_SMALL_PRODUCT", small)
    rng = np.random.default_rng(seed)
    with config.override(**presets.iit4_2023):
        for _ in range(20):
            system = random_system(rng)
            check_all_pairs(system)
            # The systems with cuts share the tables of the intact one.
            for _ in range(2):
                cut = rng.random((len(system.unit_indices),) * 2) < 0.4
                partition = EdgeCut(system.unit_indices, cut.astype(int))
                check_all_pairs(system.apply_partition(partition))


@pytest.mark.parametrize("largest", [4, 16, 2**23])
def test_average_of_a_product_in_halves_matches_exact_fractions(monkeypatch, largest):
    """The products are formed in two halves, with inputs held if tables get too large."""
    monkeypatch.setattr(_mean_product, "_SMALL_PRODUCT", 1)
    monkeypatch.setattr(_mean_product, "_MAX_TABLE", largest)
    monkeypatch.setattr(_mean_product, "_HIGH_COST", 1)
    rng = np.random.default_rng(largest)
    for _ in range(60):
        sizes = {int(p): int(rng.integers(1, 4)) for p in rng.permutation(9)[:5]}
        tables = []
        for _ in range(int(rng.integers(1, 7))):
            own = tuple(sorted(p for p in sizes if rng.random() < 0.4))
            table = rng.random((*(sizes[p] for p in own), int(rng.integers(2, 4))))
            tables.append((table, own))
        total = np.array(0)
        for at in states(sorted(sizes), sizes):
            rows = [exactly(table[tuple(at[p] for p in own)]) for table, own in tables]
            product = rows[0]
            for row in rows[1:]:
                product = np.multiply.outer(product, row)
            total = total + product
        got = _mean_product.mean_product(tables)
        assert got.shape == total.shape
        assert_close(got, total / math.prod(sizes.values()))


def test_unreachable_state_has_effects_but_no_causes():
    """A state without a predecessor has no cause repertoire (Eq. 4 is undefined)."""
    copy = np.eye(2)
    substrate = Substrate.from_factors([copy, copy], parents=[(0,), (0,)])
    with config.override(**presets.iit4_2023, validate_system_states=False):
        system = System(substrate, (0, 1))
        with pytest.raises(StateUnreachableBackwardsError):
            system.cause_repertoire((0,), (0,))
        assert system.effect_repertoire((0,), (1,)).squeeze().tolist() == [1, 0]


def test_average_below_the_smallest_float_is_kept_exactly():
    """A possible state must not pass for an impossible one because of rounding."""
    tiny = 2.0**-1074
    # Unit 1 has three states and random input. Only its last state can turn unit 0 ON.
    tables = [np.array([[1, 0], [1, 0], [1, tiny]]), np.array([0.5, 0.25, 0.25])]
    substrate = Substrate.from_factors(tables, parents=[(1,), ()])
    marginals = marginalization.cause_marginal(substrate.factored_tpm, (0, 0), (0,))
    assert marginals.compact_factor(0).tolist() == [1, 0]
    numerators, divisor = marginals.exact[0]
    # Eq. 4, with the weights 1, 1 and 1 - tiny that unit 0 being OFF gives
    tiny = Fraction(tiny)
    assert Fraction(int(numerators[1]), int(divisor)) == tiny * (1 - tiny) / (3 - tiny)
