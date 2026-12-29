"""Compare PyPhi with an independent implementation of IIT 4.0.

:mod:`test.reference.iit4` follows the equations of the papers one by one, in exact
arithmetic, and lists all ties. Here every candidate system of small networks is analyzed
with both: φₛ and everything that it is made of, every mechanism over every purview, the
distinctions, Φ, and the complexes. The smaller candidates have background units.

The networks are small, but chosen for what goes wrong most easily: ties, probabilities that
are not floats, units with more than two states, and unequal numbers of states. The examples
that other tests use are among them.

Probabilities such as 0.1 are rounded when PyPhi stores them, and the reference takes them as
they are. Where φ is 0, PyPhi has to find exactly 0.
"""

import random
from fractions import Fraction
from functools import cache
from itertools import product
from math import exp

import numpy as np
import pytest
from hypothesis import given
from hypothesis import settings

import pyphi
from pyphi import examples
from pyphi.direction import Direction
from pyphi.models.explanation import NullResultReason
from pyphi.models.partitions import EdgeCut
from test import example_substrates
from test.hypothesis_utils import binary_transition
from test.hypothesis_utils import example_budget
from test.reference import iit4
from test.reference.iit4 import CAUSE
from test.reference.iit4 import DIRECTIONS
from test.reference.iit4 import EFFECT

PRESETS = {2023: pyphi.iit4_2023, 2026: pyphi.iit4_2026}
VERSIONS = pytest.mark.parametrize("version", PRESETS)


def approx(value):
    if value is None:
        return None
    if isinstance(value, list):
        value = [float(x) for x in value]
    return pytest.approx(value, rel=1e-14, abs=1e-12)


def same_phi(found, expected):
    """Return whether φ is the same. It is 0 only if it should be."""
    return found == approx(expected) and (found > 0) == (expected > iit4.EQUAL)


# Networks


def network(num_states, distribution):
    """Return the transition probabilities of a substrate as the reference takes them.

    ``distribution(i, u)`` has the probabilities of the states of unit i after the state u, or
    only that of state 1 for a binary unit.
    """

    def row(u):
        probabilities = (distribution(i, u) for i in range(len(u)))
        return [
            p if isinstance(p, tuple) else (1 - Fraction(p), Fraction(p))
            for p in probabilities
        ]

    return {u: row(u) for u in product(*map(range, num_states))}


def gates(num_units, function, noise="1/8"):
    """Return binary units that compute ``function(u)`` and err with some probability."""
    e = Fraction(noise)
    return network([2] * num_units, lambda i, u: e + (1 - 2 * e) * int(function(u)[i]))


def random_network(seed, num_states, denominator):
    """Return a network whose probabilities are multiples of 1 / denominator, and a state."""
    rng = random.Random(seed)

    def distribution(i, u):
        cuts = sorted(rng.randint(0, denominator) for _ in range(num_states[i] - 1))
        ends = zip([0, *cuts], [*cuts, denominator], strict=True)
        return tuple(Fraction(b - a, denominator) for a, b in ends)

    tpm = network(num_states, distribution)
    return tpm, rng.choice([u for u in tpm if reachable(tpm, u)])


def reachable(tpm, state):
    return any(
        all(p[v] for p, v in zip(row, state, strict=True)) for row in tpm.values()
    )


def network_of(substrate):
    """Return the transition probabilities of a PyPhi substrate of binary units."""
    n = substrate.size
    p = [np.broadcast_to(substrate.tpm.factor(i), [2] * (n + 1)) for i in range(n)]
    return network([2] * n, lambda i, u: str(float(p[i][u][1])))


def copy_with_errors(num_states):
    """Return units that copy their left neighbor, or else are in any other state."""

    def distribution(i, u):
        copied = min(u[i - 1], num_states[i] - 1)
        error = Fraction(1, 8) / (num_states[i] - 1)
        return tuple(
            Fraction(7, 8) if v == copied else error for v in range(num_states[i])
        )

    return network(num_states, distribution)


NETWORKS = {
    # The limit on φₛ in the version of 2026 applies here, and φₛ is positive.
    "copies of each other": (gates(2, lambda u: (u[1], u[0]), "1/5"), (1, 1)),
    "XOR": (gates(2, lambda u: [u[0] ^ u[1]] * 2), (0, 1)),
    "NOT": (network([2], lambda _, u: ("9/10", "3/20")[u[0]]), (1,)),
    # Two causes have the largest intrinsic information. φₛ decides between them in the version
    # of 2023, and Φ in that of 2026.
    "tied causes": (
        network(
            [2, 2],
            lambda i, u: "1/8" if u[0] == u[1] else ("9/16", "1")[u[i]],
        ),
        (0, 0),
    ),
    # Every state leads to this one with probability 1/8. So the system has no cause, and φₛ is
    # 0, although every partition changes the probability of one of the tied causes.
    "no cause": (
        network(
            [2, 2],
            lambda i, u: {
                (0, 0): ("1/2", "1/4"),
                (1, 0): ("1", "1/8"),
                (0, 1): ("1/4", "1/2"),
                (1, 1): ("1/2", "1/4"),
            }[u][i],
        ),
        (1, 1),
    ),
    # The same on paper, but 0.75 · 0.1 is rounded to a slightly larger number than 0.3 · 0.25.
    "no cause, rounded": (
        network(
            [2, 2],
            lambda i, u: {
                (0, 0): ("3/10", "1/4"),
                (1, 0): ("1/2", "3/20"),
                (0, 1): ("3/20", "1/2"),
                (1, 1): ("3/4", "1/10"),
            }[u][i],
        ),
        (1, 1),
    ),
    # Again every state leads to this one with the same probability, 1/2500. The first unit is
    # rarely OFF. P(OFF) is computed from P(ON), so it has fewer correct digits.
    "no cause, rarely OFF": (
        network(
            [2, 2],
            lambda i, u: (
                1 - Fraction(1, (500, 5)[i]) * Fraction(4) ** (u[1 - i] - u[i])
            ),
        ),
        (0, 0),
    ),
    # The present state changes the probability of no next state. Rounding makes it look as if
    # it did.
    "no effect, rounded": (
        network(
            [2, 2],
            lambda i, u: {
                (0, 0): ("1/10", "3/20"),
                (1, 0): ("3/10", "3/20"),
                (0, 1): ("1/5", "3/10"),
                (1, 1): ("1/5", "1/5"),
            }[u][i],
        ),
        (1, 1),
    ),
    # The same if the units are rarely OFF. The next state in question is the one where both
    # are, although both are ON at present.
    "no effect, rarely OFF": (
        network(
            [2, 2],
            lambda i, u: {
                (0, 0): ("93/100", "93/100"),
                (1, 0): ("99/100", "96/100"),
                (0, 1): ("93/100", "99/100"),
                (1, 1): ("95/100", "96/100"),
            }[u][i],
        ),
        (1, 1),
    ),
    # On paper, one partition makes no difference to all three units, so φₛ is 0. Rounding makes
    # it look as if every partition made one.
    "reducible system, rounded": (
        network(
            [2, 2, 2],
            lambda i, u: Fraction(
                (4 + 2 * u[1], 3 + 2 * u[0] + 2 * u[2], 1 + 3 * u[0])[i], 10
            ),
        ),
        (0, 1, 0),
    ),
    # The same for the distinction of both units. The second one is equally likely to be ON after
    # either of its own states, on average over those of the first.
    "reducible mechanism, rounded": (
        network(
            [2, 2],
            lambda i, u: {
                (0, 0): ("9/10", "6/10"),
                (1, 0): ("9/10", "3/10"),
                (0, 1): ("4/10", "8/10"),
                (1, 1): ("2/10", "1/10"),
            }[u][i],
        ),
        (0, 1),
    ),
    # Here the limit would lead to another partition if it were applied to each of them.
    "limit and partition": (
        network(
            [2, 2],
            lambda i, u: {
                (0, 0): ("0", "3/4"),
                (1, 0): ("1/2", "1/2"),
                (0, 1): ("3/4", "1/4"),
                (1, 1): ("0", "3/4"),
            }[u][i],
        ),
        (0, 1),
    ),
    "ring": (gates(3, lambda u: (u[2], u[0], u[1]), "1/10"), (0, 0, 1)),
    # Two overlapping systems have the largest φₛ. Here one of them has the larger Φ,
    "AND, OR and XOR": (
        gates(3, lambda u: (u[1] & u[2], u[0] | u[2], u[0] ^ u[1]), "1/10"),
        (0, 1, 1),
    ),
    # and here they tie in Φ too, so neither is a complex.
    "OR of the others": (gates(3, lambda u: [sum(u) > x for x in u]), (1, 0, 0)),
    "ring of 2 and 3 states": (copy_with_errors([2, 3]), (1, 1)),
    # Both units are OFF, although P(OFF) is at most 1/500 and 1/250. Each input that is ON
    # multiplies it by 9/10, so that many partitions tie. PyPhi computes P(OFF) from P(ON),
    # which leaves it fewer correct digits.
    "rarely OFF": (
        network(
            [2, 2], lambda i, u: 1 - Fraction(i + 1, 500) * Fraction(9, 10) ** sum(u)
        ),
        (0, 0),
    ),
    "deterministic": random_network(3, [2, 2, 2], 1),
    # In the version of 2026, φₛ is very small, but not 0.
    "almost deterministic": (gates(2, lambda u: (u[1], u[0]), f"1/{2**50}"), (1, 0)),
    "tenths": random_network(1, [2, 2, 2], 10),
    "2 and 4 states": random_network(5, [2, 4], 16),
    # An AND gate that has no effect on its two inputs. The connections allow only one cause
    # purview for all three units together, so there is no margin.
    "a single candidate": (
        network([2, 2, 2], lambda i, u: ((0, "1/2")[u[i]] if i else int(u[1] and u[2]))),
        (1, 1, 1),
    ),
}
EACH_NETWORK = pytest.mark.parametrize("name", [*NETWORKS])
MORE_NETWORKS = {
    "AND and OR": (gates(2, lambda u: (all(u), any(u))), (0, 1)),
    "majority": (gates(3, lambda u: [sum(u) > 1] * 3), (1, 0, 0)),
    "parity": (gates(3, lambda u: [sum(u) % 2] * 3), (1, 0, 0)),
    "separate units": (gates(3, lambda u: u), (0, 1, 0)),
    "weak connections": (gates(3, lambda u: [sum(u) > 1] * 3, "499/1000"), (1, 0, 0)),
    "ring of 3 states": (copy_with_errors([3, 3]), (2, 1)),
}
MORE_NETWORKS |= {
    f"{num_states} states, 1/{denominator}, seed {seed}": random_network(
        seed, num_states, denominator
    )
    for num_states, denominator, seed in [
        *product([(2, 2), (3, 2), (3, 3), (2, 4)], [1, 4, 10, 1000], range(2)),
        *product([(2, 2, 2)], [1, 4, 10, 1000], range(3)),
        *product([(2, 3, 2)], [1, 10, 16], [0]),
    ]
}
MORE_NETWORKS |= {
    name: (network_of(system.substrate), system.state)
    for name, system in {
        "basic": examples.basic_system(),
        "basic with noise": example_substrates.s_noised(),
        "basic with a noisy self-loop": examples.basic_noisy_selfloop_system(),
        "grid": examples.grid3_system(),
        "Oizumi et al. (2014), Fig. 4": examples.iit3_2014_fig4_system(),
        "Oizumi et al. (2014), Fig. 5A": examples.iit3_2014_fig5a_system(),
        "Oizumi et al. (2014), Fig. 5B": examples.iit3_2014_fig5b_system(),
        "rule 110": examples.rule110_system(),
        "three XOR gates": examples.xor_system(),
        "two macro units": example_substrates.macro_s(),
    }.items()
}
NETWORKS |= MORE_NETWORKS
NETWORKS["2, 3 and 4 states"] = random_network(0, [2, 3, 4], 16)  # for repertoires only


@cache
def reference(name, units):
    return iit4.System(*NETWORKS[name], units)


def substrate(tpm, cm=None):
    """Return the network as a PyPhi substrate."""
    num_states = [len(p) for p in next(iter(tpm.values()))]
    tables = [np.empty((*num_states, k)) for k in num_states]
    for u, row in tpm.items():
        for table, p in zip(tables, row, strict=True):
            table[u] = [float(x) for x in p]
    if set(num_states) == {2}:  # PyPhi gets only the probability that each unit is ON
        return pyphi.Substrate(np.stack([t[..., 1] for t in tables], axis=-1), cm=cm)
    state_space = tuple(tuple(range(k)) for k in num_states)
    return pyphi.Substrate(marginals=tables, state_space=state_space, cm=cm)


def systems(name, version=2023):
    """Yield each candidate system twice: as PyPhi has it, and as the reference does.

    The preset of the version is in effect until the last one is done.
    """
    tpm, state = NETWORKS[name]
    with pyphi.config.override(PRESETS[version]):
        for units in iit4.subsets(range(len(state))):
            yield (
                pyphi.System(substrate(tpm), state, subset=units),
                reference(name, units),
            )


def state_of(specification):
    """Return the state that PyPhi reports as a set of (unit, state) pairs."""
    return frozenset(zip(specification.purview, specification.state, strict=True))


def states_of(sia):
    return tuple(state_of(sia.system_state[Direction[d]]) for d in DIRECTIONS)


def margin(values):
    """Return the distance between the two largest values, if there are two."""
    values = sorted(values)
    return values[-1] - values[-2] if len(values) > 1 else None


# The reference itself


def test_reference_reproduces_printed_values():
    """Albantakis et al. (2023), Figs. 1 and 2, with the units of Eq. (60) and k = 4."""
    weights = [[-0.2, 0.7, 0.2], [0.7, -0.2, 0], [0, -0.8, 0.2]]  # from A, B and C

    def probability(i, u):
        total = sum(w[i] * (1 if x else -1) for w, x in zip(weights, u, strict=True))
        # As a decimal number, it is exactly 1 minus the probability for the opposite input.
        return str(round(1 / (1 + exp(-4 * total)), 9))

    tpm, state = network([2, 2, 2], probability), (0, 1, 1)
    system = {units: iit4.System(tpm, state, units) for units in iit4.subsets(range(3))}
    printed = {(0,): 0.04, (2,): 0.21, (0, 1): 0.17, (0, 1, 2): 0.13}
    assert {x: round(float(system[x].phi_s()), 2) for x in printed} == printed
    assert iit4.complexes(tpm, state) == [(0, 1), (2,)]
    ((cause, effect),) = system[0, 1].solutions()
    assert cause == effect == {(0, 1), (1, 0)}
    distinctions = system[0, 1].distinctions(cause, effect).items()
    phi_d = {units: round(float(d.phi), 2) for units, (d,) in distinctions}
    assert phi_d == {(0,): 0.33, (1,): 0.32, (0, 1): 0.07}


# Mechanisms


def compare_repertoire(system, expected, direction, m, purview, severed=frozenset()):
    states = expected.states(purview)
    p = {z: expected.pi(direction, m, z, severed) for z in states}
    if direction == CAUSE:
        p = {z: x / sum(p.values()) for z, x in p.items()}
    found = system.repertoire(Direction[direction], iit4.units_of(m), purview)
    num_states = enumerate(expected.num_states)
    assert found.shape == tuple(k if i in purview else 1 for i, k in num_states)
    for z in states:
        where = tuple(dict(z).get(i, 0) for i in range(found.ndim))
        assert found[where] == approx(p[z]), (direction, sorted(m), sorted(z), severed)


def test_severed_connections():
    """An input is averaged if a partition or the connectivity matrix leaves it out."""
    rng = random.Random(0)
    for system, expected in systems("2, 3 and 4 states"):
        units, n = expected.units, len(expected.num_states)
        connections = list(product(units, repeat=2))
        for k in range(1, len(connections) + 1, 2):
            severed = rng.sample(connections, k)
            cut = np.zeros((n, n), int)
            cut[tuple(zip(*severed, strict=True))] = 1
            partition = EdgeCut(units, cut[np.ix_(units, units)])
            found = [system.apply_partition(partition)]
            if len(units) == n:  # else the background units would lose inputs too
                tpm, state = NETWORKS["2, 3 and 4 states"]
                with pyphi.config.override(validate_connectivity=False):
                    found.append(pyphi.System(substrate(tpm, 1 - cut), state))
            mechanisms = map(frozenset, iit4.subsets(expected.state))
            cases = product(found, DIRECTIONS, mechanisms, iit4.subsets(units))
            for cut_system, direction, m, purview in cases:
                compare_repertoire(cut_system, expected, direction, m, purview, severed)


@EACH_NETWORK
def test_mechanisms(name):
    tpm, _ = NETWORKS[name]
    for system, expected in systems(name):
        for units in iit4.subsets(expected.units):
            m = frozenset(x for x in expected.state if x[0] in units)
            for direction, search in ((CAUSE, system.mic), (EFFECT, system.mie)):
                phi = {}
                for purview in iit4.subsets(expected.units):
                    value = compare_purview(system, expected, direction, m, purview)
                    if is_candidate(tpm, direction, units, purview):
                        phi[purview] = value
                candidates = system.potential_purviews(Direction[direction], units)
                assert set(phi) == set(candidates)
                found = search(units)
                largest, purviews = expected.purviews(direction, m)
                assert found.phi == approx(largest)
                if largest > iit4.EQUAL:
                    assert found.purview_margin == approx(margin(phi.values()))
                    ties = {x.purview for x in found.purview_ties}
                    assert ties == {iit4.units_of(z) for z in purviews} & set(phi)


def is_candidate(tpm, direction, mechanism, purview):
    """Return whether connections hold all units of the mechanism and the purview together.

    PyPhi leaves other purviews out. φ is 0 if a unit of the mechanism has no connection with
    the purview, or if they divide into separate groups. If a unit of the purview has no
    connection with the mechanism, φ is at least as large without it. It is equal only for
    effects on a unit that is always in the same state, and then φₛ is 0.
    """

    def connected(i, j):
        return any(row[j] != tpm[*u[:i], 0, *u[i + 1 :]][j] for u, row in tpm.items())

    links = [
        {("mechanism", m), ("purview", z)}
        for m, z in product(mechanism, purview)
        if connected(*((m, z) if direction == EFFECT else (z, m)))
    ]
    group = {("mechanism", mechanism[0])}
    for _ in links:
        group = group.union(*(link for link in links if link & group))
    return len(group) == len(mechanism) + len(purview)


def compare_purview(system, expected, direction, m, purview):
    """Compare all that a mechanism specifies over one purview, and return its φ."""
    where = (direction, sorted(m), purview)
    mechanism = iit4.units_of(m)
    compare_repertoire(system, expected, direction, m, purview)

    minima = {
        z: expected.mechanism_minimum(direction, m, z)
        for z in expected.specified_states(direction, m, purview)
    }
    best = iit4.largest(minima, lambda z: minima[z].phi)
    found = system.find_mip(Direction[direction], mechanism, purview)
    assert same_phi(found.phi, minima[best[0]].phi), where
    compare_information(found.specified_state, expected, direction, m)

    minimum = minima[state_of(found.specified_state)]
    partitions = {severed(x.partition, direction) for x in found.partition_ties}
    if minimum.phi > iit4.EQUAL:
        tied_states = {state_of(x.specified_state) for x in found.state_ties}
        assert tied_states == set(best), where
        assert partitions == minimum.partitions, where
        cut = severed(found.partition, direction)
        normalized = minimum.phi / capacity(expected, cut)
        assert found.normalized_phi == approx(normalized), where
        assert found.partition_margin == approx(minimum.margin), where
    else:  # the search may stop at the first partition that makes no difference
        assert partitions <= minimum.partitions, where
        assert found.partition_margin in (None, approx(minimum.margin)), where
    return minimum.phi


def compare_information(specified, expected, direction, m):
    """Compare the intrinsic information of the specified state and of the runner-up."""
    units = specified.purview
    ii = {z: expected.information(direction, m, z) for z in expected.states(units)}
    first = state_of(specified)
    second = frozenset(zip(units, specified.runner_up_state, strict=True))
    assert specified.intrinsic_specification == approx(ii[first]), (units, first)
    assert specified.state_margin == approx(margin(ii.values())), (units, first)
    assert first != second, (units, first)
    assert ii[first] - ii[second] == approx(margin(ii.values())), (units, second)


def capacity(expected, partition):
    """Return the most that the severed connections can add to φ, by which it is divided."""
    return sum(iit4.log2(expected.num_states[source]) for source, _ in partition)


def severed(partition, direction):
    """Return the severed connections of a mechanism's partition as (source, target).

    PyPhi describes them all as running from the mechanism to the purview.
    """
    connections = partition.removed_edges()
    if direction == EFFECT:
        return connections
    return frozenset((j, i) for i, j in connections)


# Systems


@VERSIONS
@EACH_NETWORK
@pytest.mark.parametrize("stop", [True, False])
def test_systems(name, version, stop):
    """The result is the same whether or not the search stops at the first φ of 0."""
    for system, expected in systems(name, version):
        with pyphi.config.override(shortcircuit_partitions=stop):
            compare_system(system.sia(), expected, version)


@VERSIONS
def test_tied_partitions_of_a_system(version):
    """PyPhi lists all of them if the last criterion, their order, is left out."""
    tpm, state = NETWORKS["ring"]
    with pyphi.config.override(PRESETS[version]):
        *criteria, _ = pyphi.config.system_partition_tie_resolution
        with pyphi.config.override(system_partition_tie_resolution=criteria):
            ties = pyphi.System(substrate(tpm), state).sia().ties
    (minimum,) = reference("ring", (0, 1, 2)).solutions(version).values()
    assert len(minimum.partitions) == 3
    assert {x.partition.removed_edges() for x in ties} == minimum.partitions
    assert [x.phi for x in ties] == approx([minimum.phi] * 3)


def is_rejected(sia):
    """Return whether PyPhi rejects a system because its tied states also tie in Φ.

    It does so if their structures differ in more than the names of units and states. The
    papers don't say when structures are identical, and the reference leaves it open.
    """
    return NullResultReason.NONUNIQUE_SYSTEM_STATE in (sia.reasons or ())


def compare_system(found, expected, version):
    where, s = expected.units, expected.state
    if is_rejected(found):
        assert found.pre_specificity_phi == approx(expected.phi_s(version)), where
        assert len(expected.structures(version)) > 1, where
        return
    assert same_phi(found.phi, expected.phi_s(version)), where
    if found.system_state is None:  # not strongly connected
        assert found.phi == 0, where
        return
    states = states_of(found)
    for direction, z in zip(DIRECTIONS, states, strict=True):
        key = Direction[direction]
        compare_information(found.system_state[key], expected, direction, s)
        if not found.reasons:
            differentiation = expected.differentiation(direction, z)
            assert found.intrinsic_differentiation[key] == approx(differentiation), where

    minimum = expected.solutions(version)[states]
    if NullResultReason.NO_STRONG_CONNECTIVITY in (found.reasons or ()):
        assert minimum.phi == 0, where
        return
    if found.reasons:  # no cause or no effect
        assert minimum == iit4.Minimum(0), where
        return
    ties = found.ties or (found,)
    assert all(x.phi == approx(minimum.phi) for x in ties), where
    if minimum.phi > iit4.EQUAL:
        assert {states_of(x) for x in ties} == set(expected.solutions(version)), where
    if len(where) == 1:  # no partition
        return

    def phi(cut):  # φ_c and φ_e
        pairs = zip(DIRECTIONS, states, strict=True)
        return [expected.phi(direction, s, z, cut) for direction, z in pairs]

    cut = found.partition.removed_edges()
    assert cut in minimum.partitions, where
    if minimum.phi > iit4.EQUAL:
        assert [found.cause.phi, found.effect.phi] == approx(phi(cut)), where
        normalized = minimum.phi / capacity(expected, cut)
        assert found.normalized_phi == approx(normalized), where
        assert found.partition_margin == approx(minimum.margin), where
        if minimum.margin > iit4.EQUAL:
            second = found.runner_up
            second_phi = min(phi(second.partition.removed_edges()))
            assert second.phi == approx(second_phi), where
            assert second.gap == approx(minimum.margin), where
    else:
        assert found.partition_margin in (None, approx(minimum.margin)), where


# Cause-effect structures


@VERSIONS
@EACH_NETWORK
def test_structures(name, version):
    tpm, _ = NETWORKS[name]
    for system, expected in systems(name, version):
        compare_structure(system.ces(), expected, version, tpm)


def compare_structure(found, expected, version, tpm):
    # The states with the largest φₛ, also if it is 0. That with the largest Φ counts.
    structures = {
        states: {
            units: [
                d
                for d in tied
                if is_candidate(tpm, EFFECT, units, iit4.units_of(d.effect))
            ]
            for units, tied in expected.distinctions(*states).items()
        }
        for states in expected.solutions(version)
    }
    distinctions = found.distinctions
    tied = structures[states_of(found.sia)]
    assert {d.mechanism for d in distinctions} == set(tied)
    chosen = [
        d
        for x in distinctions
        for d in tied[x.mechanism]
        if d.phi == approx(x.phi)
        and d.cause == state_of(x.cause.specified_state)
        and d.effect == state_of(x.effect.specified_state)
    ]
    assert len(chosen) == len(tied)
    assert found.big_phi == approx(iit4.big_phi(chosen))
    if len(chosen) < 10:  # every further distinction doubles the number of sets
        compare_relations(distinctions, chosen)
    assert found.big_phi == approx(max(map(iit4.largest_big_phi, structures.values())))


def compare_relations(found, expected):
    """Compare φ of every relation between the distinctions of a structure."""
    listed = iit4.relations(expected)
    total = sum(d.phi for d in expected) + sum(listed.values())
    assert abs(total - iit4.big_phi(expected)) < iit4.EQUAL
    with pyphi.config.override(relation_computation="CONCRETE"):
        relations = pyphi.relations.relations(found)
    assert {
        frozenset(d.mechanism for d in relation): relation.phi for relation in relations
    } == pytest.approx(
        {
            frozenset(iit4.units_of(d.mechanism) for d in related): float(phi)
            for related, phi in listed.items()
        },
        abs=1e-12,
    )


@VERSIONS
@EACH_NETWORK
def test_complexes(name, version):
    tpm, state = NETWORKS[name]
    with pyphi.config.override(PRESETS[version]):
        found = substrate(tpm).complexes(state)
        sias = substrate(tpm).all_sias(state)
    rejected = {x.unit_indices for x in sias if is_rejected(x)}
    expected = iit4.complexes(tpm, state, version, rejected)
    assert sorted(x.unit_indices for x in found) == expected


# More networks


@pytest.mark.parametrize("name", MORE_NETWORKS)
def test_more_networks(name):
    test_mechanisms(name)
    for version in PRESETS:
        test_systems(name, version, stop=False)
        test_structures(name, version)
        test_complexes(name, version)


LARGER_SYSTEMS = {
    "four units": example_substrates.micro_s,
    "four units and one in the background": example_substrates.big_subsys_0_thru_3,
    "five units, all connected": example_substrates.big_subsys_all_complete,
    "rule 152": example_substrates.rule152_s,
    "rule 154": examples.rule154_system,
}


@cache
def larger_reference(name):
    system = LARGER_SYSTEMS[name]()
    return iit4.System(network_of(system.substrate), system.state, system.unit_indices)


@VERSIONS
@pytest.mark.parametrize("name", LARGER_SYSTEMS)
def test_larger_systems(name, version):
    with pyphi.config.override(PRESETS[version]):
        found = LARGER_SYSTEMS[name]().sia()
    compare_system(found, larger_reference(name), version)


@pytest.mark.parametrize(
    "name",
    [
        "four units",
        "four units and one in the background",
        pytest.param("rule 152", marks=pytest.mark.slow),
        pytest.param("rule 154", marks=pytest.mark.slow),
    ],
)
def test_larger_structures(name):
    """For five units, the reference takes two or three minutes."""
    for version, preset in PRESETS.items():
        with pyphi.config.override(preset):
            system = LARGER_SYSTEMS[name]()
            found = system.ces()
        tpm = network_of(system.substrate)
        compare_structure(found, larger_reference(name), version, tpm)


@settings(max_examples=example_budget(10), deadline=None)
@given(binary_transition(levels=(0, 1, 0.5, 0.25, 0.1, 0.3, 0.9)))
def test_random_networks(transition):
    """The nightly run draws many more of them."""
    substrate, _, state = transition
    tpm = network_of(substrate)
    expected = iit4.System(tpm, state)
    for version, preset in PRESETS.items():
        with pyphi.config.override(preset):
            found = pyphi.System(substrate, state).ces()
        compare_system(found.sia, expected, version)
        compare_structure(found, expected, version, tpm)
