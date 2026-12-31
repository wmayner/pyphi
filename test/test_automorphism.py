import pickle
from itertools import combinations
from itertools import permutations
from types import SimpleNamespace

import numpy as np
import pytest
from hypothesis import given
from hypothesis import settings
from hypothesis import strategies as st

from pyphi import Direction
from pyphi import Substrate
from pyphi import System
from pyphi import _symmetry
from pyphi import automorphism as auto
from pyphi import config
from pyphi.conf import presets
from pyphi.partition import system_partitions
from pyphi.utils import all_states
from test import example_substrates as es
from test.hypothesis_utils import example_budget


def _relabeled(joint, perm):
    """A joint TPM with unit ``perm[i]`` in position ``i``."""
    n = len(perm)
    return joint.transpose((*perm, n, n + 1))[..., list(perm), :]


@pytest.mark.parametrize(
    ("make", "count"),
    [
        (es.and_xor_substrate, 1),
        (es.symmetric_triple_substrate, 6),
        (es.dual_and_xor_substrate, 2),
        (lambda: _ring([0.2] * 5), 5),
        (lambda: _ring([0.2, 0.4] * 3), 3),
    ],
)
def test_automorphisms_are_the_orders_that_leave_the_tpm_unchanged(make, count):
    substrate = make()
    joint = substrate.tpm.to_joint()
    unchanged = [
        perm
        for perm in permutations(range(substrate.size))
        if np.array_equal(_relabeled(joint, perm), joint)
    ]
    assert auto.substrate_automorphisms(substrate) == tuple(unchanged)
    assert len(unchanged) == count


def test_canonical_form_invariant_under_relabeling():
    s_ax = es.and_xor_substrate()
    s_xa = es.xor_and_substrate()
    canon_ax, _ = auto.substrate_canonical_form(s_ax)
    canon_xa, _ = auto.substrate_canonical_form(s_xa)
    assert canon_ax == canon_xa


def test_canonical_keys_have_a_fixed_byte_order():
    ranked = _symmetry.RankedTPM.of(es.and_xor_substrate().tpm)
    assert all(table.dtype == np.dtype("<i8") for table in ranked.tables)


def test_canonical_permutation_maps_to_canonical_form():
    s = es.xor_and_substrate()
    canon, perm = auto.substrate_canonical_form(s)
    assert np.array_equal(_relabeled(s.tpm.to_joint(), perm), canon.tpm.to_joint())


def test_isomorphic_pair_and_nonisomorphic_pair():
    assert auto.are_substrates_isomorphic(es.and_xor_substrate(), es.xor_and_substrate())
    assert auto.are_substrates_isomorphic(es.and_xor_substrate(), es.and_xor_substrate())
    # Different node counts -> not isomorphic (2 nodes vs 3 nodes).
    assert not auto.are_substrates_isomorphic(
        es.and_xor_substrate(), es.symmetric_triple_substrate()
    )


def test_isomorphism_symmetric():
    a, b = es.and_xor_substrate(), es.xor_and_substrate()
    assert auto.are_substrates_isomorphic(a, b) == auto.are_substrates_isomorphic(b, a)


def test_canonical_state_linchpin():
    # The two permuted substrates' corresponding states must canonicalize equal.
    s_ax = es.and_xor_substrate()
    s_xa = es.xor_and_substrate()
    assert auto.canonical_state(s_ax, (0, 1)) == auto.canonical_state(s_xa, (1, 0))


def test_canonical_state_idempotent_on_canonical_substrate():
    s = es.and_xor_substrate()
    canon, perm = auto.substrate_canonical_form(s)
    state = (1, 0)
    canon_state = tuple(state[perm[i]] for i in range(len(perm)))
    assert auto.canonical_state(canon, canon_state) == auto.canonical_state(s, state)


@settings(max_examples=example_budget(50))
@given(bits=st.lists(st.integers(0, 1), min_size=2, max_size=2))
def test_canonical_state_orbit_invariant(bits):
    # and_xor and xor_and are related by sigma=(1,0): state s on and_xor
    # corresponds to s'[i]=s[sigma[i]] on xor_and.
    s_ax = es.and_xor_substrate()
    s_xa = es.xor_and_substrate()
    sigma = (1, 0)
    s = tuple(bits)
    s_prime = tuple(s[sigma[i]] for i in range(2))
    assert auto.canonical_state(s_ax, s) == auto.canonical_state(s_xa, s_prime)


# ---- networks whose units look alike ----


def _together(groups):
    """Units that depend on groups of units.

    The more of a unit's groups are ON as a whole, the more often it is ON. There is a
    list of groups for each unit.
    """
    factors, parents = [], []
    for each in groups:
        inputs = sorted({unit for group in each for unit in group})
        states = dict(zip(inputs, np.indices((2,) * len(inputs)), strict=True))
        count = sum(np.prod([states[unit] for unit in group], axis=0) for group in each)
        on = 0.1 + 0.8 * count / len(each)
        factors.append(np.stack([1 - on, on], axis=-1))
        parents.append(tuple(inputs))
    return Substrate.from_factors(factors, parents)


def _by_the_last_unit(groups):
    """The last unit depends on these groups of the others, which copy themselves."""
    n = max(unit for group in groups for unit in group) + 1
    return _together([*([(unit,)] for unit in range(n)), groups])


def _undirected(n, are_neighbors):
    """Each unit counts its neighbors that are ON."""
    return _together(
        [[(v,) for v in range(n) if u != v and are_neighbors(u, v)] for u in range(n)]
    )


def _in_grid(offsets):
    """The units are in a four by four grid without borders."""
    return _undirected(
        16, lambda u, v: ((u // 4 - v // 4) % 4, (u % 4 - v % 4) % 4) in offsets
    )


LINES = [(i, (i + 1) % 7, (i + 3) % 7) for i in range(7)]
"""The lines of the Fano plane. Any two of the seven points are on one of them."""

LOOK_ALIKE = {
    "a unit that combines others in pairs": (_by_the_last_unit([(0, 1), (2, 3)]), 8),
    "units that combine each other in pairs": (
        _together([[(0, 1), (2, 3), (4, 5)]] * 6),
        48,
    ),
    "a unit that combines others in triples": (_by_the_last_unit(LINES), 168),
    # In both, each unit has six neighbors. It shares two with each other unit.
    "rows and columns": (
        _in_grid({(0, i) for i in (1, 2, 3)} | {(i, 0) for i in (1, 2, 3)}),
        1152,
    ),
    "Shrikhande graph": (
        _in_grid({(0, 1), (0, 3), (1, 0), (3, 0), (1, 1), (3, 3)}),
        192,
    ),
    # Each unit has two neighbors.
    "two triangles and a hexagon": (
        _undirected(
            12,
            lambda u, v: (u // 3 == v // 3)
            if min(u, v) < 6
            else (u - v) % 6 in (1, 5) and max(u, v) >= 6,
        ),
        864,
    ),
}


def _renumbered(substrate, seed):
    """Return a substrate with its units in a random order, and the order."""
    order = np.random.default_rng(seed).permutation(len(substrate)).tolist()
    return Substrate(substrate.tpm.permute_units(order)), order


@pytest.mark.parametrize("name", LOOK_ALIKE)
def test_units_that_look_alike_have_a_canonical_order(name):
    substrate, count = LOOK_ALIKE[name]
    assert len(auto.substrate_automorphisms(substrate)) == count
    expected = auto._canonical(substrate, 13).key
    for seed in range(3):
        moved, _ = _renumbered(substrate, seed)
        assert auto._canonical(moved, 13).key == expected


def test_networks_that_look_alike_are_told_apart():
    """Two copies of the Fano plane can have none, one, three or all lines in common.

    Any two of the seven points are on two of these lines, though.
    """
    planes = {}
    for order in permutations(range(7)):
        lines = [tuple(sorted(order[point] for point in line)) for line in LINES]
        shared = len({tuple(sorted(line)) for line in LINES} & set(lines))
        if shared not in planes:
            planes[shared] = _by_the_last_unit([*LINES, *lines])
    assert set(planes) == {0, 1, 3, 7}
    grids = [LOOK_ALIKE[name][0] for name in ("rows and columns", "Shrikhande graph")]
    for one, other in [*combinations(planes.values(), 2), grids]:
        assert not auto.are_substrates_isomorphic(one, other)
        assert auto.are_substrates_isomorphic(one, _renumbered(one, 0)[0])


def test_the_choice_between_tied_states_does_not_depend_on_the_numbering():
    """The last unit reads two pairs. In some of the states one pair is OFF, and in the
    others one unit of each pair."""
    substrate, _ = LOOK_ALIKE["a unit that combines others in pairs"]
    on = (1,) * 5
    states = [state for state in all_states((2,) * 5) if sum(state) == 3 and state[4]]
    chosen = set()
    for seed in range(8):
        moved, order = _renumbered(substrate, seed)
        pairs = {(tuple(state[u] for u in order), on): state for state in states}
        state = pairs[auto.canonical_state_pair(System(moved, on), list(pairs))]
        chosen.add(state[0] == state[1])
    assert len(chosen) == 1


@pytest.mark.parametrize("states", [(), ((0, 0, 1, 1, 1),), ((0, 1, 0, 1, 1), (1,) * 5)])
def test_partitions_have_the_same_key_if_symmetries_turn_them_into_each_other(states):
    """The key does not depend on the numbering. Symmetries have to keep the states that
    the system specifies."""
    substrate, _ = LOOK_ALIKE["a unit that combines others in pairs"]
    symmetries = [
        order
        for order in auto.substrate_automorphisms(substrate)
        if all(tuple(state[u] for u in order) == state for state in states)
    ]
    assert len(symmetries) == (4 if len(states) == 1 else 2 if states else 8)
    known = {}
    for seed in range(3):
        moved, order = _renumbered(substrate, seed)
        specified = [tuple(state[u] for u in order) for state in states]
        key = auto.canonical_partition_key_fn(
            System(moved, (1,) * 5), state_pair=(*specified, None, None)[:2]
        )
        for partition in system_partitions(range(5)):
            cut = frozenset((order[a], order[b]) for a, b in partition.removed_edges())
            kind = frozenset(frozenset((s[a], s[b]) for a, b in cut) for s in symmetries)
            assert known.setdefault(kind, key(partition)[0]) == key(partition)[0]
    assert len(set(known.values())) == len(known)


def test_exchanging_units_exchanges_the_partitions_of_tied_states():
    """A symmetry turns one tied state into another, so also the cut reported for it."""
    # Each unit is 1 if both had the same state, so 0, 0 follows from 1, 0 and from 0, 1.
    system = System(Substrate([[1, 1], [0, 0], [0, 0], [1, 1]]), (0, 0))
    with config.override(
        presets.iit4_2023,
        mechanism_partition_tie_resolution=("NORMALIZED_PHI", "PARTITION_LEX"),
    ):
        mip = system.find_mip(Direction.CAUSE, (0, 1), (0, 1))
    cuts = {
        tie.specified_state.state: tie.partition.removed_edges()
        for tie in mip.state_ties
    }
    assert set(cuts) == {(1, 0), (0, 1)}
    assert cuts[1, 0] == {(1 - a, 1 - b) for a, b in cuts[0, 1]}


def test_causes_tell_apart_states_that_are_the_same_for_the_effects():
    """The state that is chosen moves along when the units are exchanged."""
    on = np.random.default_rng(0).random((2, 2, 2, 3))
    # While C is 0, A and B are interchangeable. C may have been 1 before, though, and
    # then they weren't.
    on[:, :, 0, 1] = on[:, :, 0, 0].T
    system, exchanged = (
        System(Substrate(probabilities), (0, 0, 0), subset=(0, 1))
        for probabilities in (on, on.transpose(1, 0, 2, 3)[..., [1, 0, 2]])
    )
    effects = Substrate(system.proper_effect_marginal)
    assert auto.substrate_automorphisms(effects) == ((0, 1), (1, 0))
    assert not _symmetry.of_system(system)
    states = [((0, 1), None), ((1, 0), None)]
    chosen, _ = auto.canonical_state_pair(system, states)
    assert auto.canonical_state_pair(exchanged, states) == (chosen[::-1], None)


def test_the_choice_between_states_follows_a_new_background_conditioning():
    """The probabilities of causes depend on it, and with them what is symmetric."""
    on = np.random.default_rng(0).random((2, 2, 2, 3))
    on[:, :, 0, 1] = on[:, :, 0, 0].T
    states = [((0, 1), None), ((1, 0), None)]
    system = System(Substrate(on), (0, 0, 0), subset=(0, 1))
    options = ["CONDITION_CURRENT_STATE", "CAUSAL_MARGINALIZATION"]
    chosen = []
    for option in options:
        with config.override(background_conditioning=option):
            # The first is chosen if the units are interchangeable.
            chosen.append(
                {auto.canonical_state_pair(system, s) for s in (states, states[::-1])}
            )
    assert [len(each) for each in chosen] == [2, 1]


def test_the_order_for_tied_partitions_is_found_once_and_only_if_needed(monkeypatch):
    """It takes long to find, and most searches never compare tied partitions."""
    found = []

    def finding(*args):
        found.append(_symmetry.canonical_order(*args))
        return found[-1]

    monkeypatch.setattr(auto, "canonical_order", finding)
    system = System(es.symmetric_triple_substrate(), (0, 0, 0))
    partitions = list(system_partitions(system.unit_indices))
    key = auto.canonical_partition_key_fn(system)
    assert not found
    keys = [key(partition) for partition in partitions]
    # A worker process gets a copy like this one.
    copy = pickle.loads(pickle.dumps(key))
    assert [copy(partition) for partition in partitions] == keys
    assert len(found) == 1


def test_structure_signature_and_isomorphism():
    import pyphi
    from pyphi import examples

    with pyphi.config.override(progress_bars=False):
        system = examples.grid3_system()
        ces = system.ces()
        perm = (2, 0, 1)
        permuted_ces = es.permuted_system(system, perm).ces()

    # equal signatures under the inverse relabeling
    inverse = {old: perm.index(old) for old in range(3)}
    assert auto.structure_signature(ces.relabel(inverse)) == auto.structure_signature(
        permuted_ces
    )

    # object equality is index-based and fails across the relabeling...
    assert ces != permuted_ces
    # ...but the structures are isomorphic
    assert auto.are_structures_isomorphic(ces, permuted_ces)


def test_non_isomorphic_structures():
    import pyphi
    from pyphi import examples

    with pyphi.config.override(progress_bars=False):
        xor_ces = examples.xor_system().ces()
        grid3_ces = examples.grid3_system().ces()
    assert not auto.are_structures_isomorphic(xor_ces, grid3_ces)


def test_isomorphism_is_reflexive():
    import pyphi
    from pyphi import examples

    with pyphi.config.override(progress_bars=False):
        ces = examples.xor_system().ces()
    assert auto.are_structures_isomorphic(ces, ces)


def test_isomorphism_rounding_follows_config_precision():
    """Substrate isomorphism compares TPM entries rounded to
    config.precision decimals, not a hardcoded 12: a 1e-13
    perturbation is invisible at precision 12 and visible at precision 14."""
    import numpy as np

    from pyphi.automorphism import are_substrates_isomorphic

    tpm = np.array([[0.2, 0.5], [0.6, 0.3], [0.4, 0.8], [0.7, 0.1]])
    perturbed = tpm.copy()
    perturbed[0, 0] += 1e-13
    a = Substrate(tpm)
    b = Substrate(perturbed)
    with config.override(precision=12):
        assert are_substrates_isomorphic(a, b)
    with config.override(precision=14):
        assert not are_substrates_isomorphic(a, b)


# Structure signatures compare φ with a tolerance, not on a rounding grid
# -----------------------------------------------------------------------------

# Two values 6e-16 apart on either side of a boundary of the 13-decimal grid:
# they are equal within the default tolerance but round to different values.
_BOUNDARY = 0.12345678901235
_BELOW = _BOUNDARY - 3e-16
_ABOVE = _BOUNDARY + 3e-16


def _mice(direction, mechanism, purview, state, phi=0.5, current=(1, 1, 1)):
    """A stand-in for a cause or an effect."""
    return SimpleNamespace(
        direction=direction,
        mechanism=mechanism,
        mechanism_state=tuple(current[unit] for unit in mechanism),
        purview=purview,
        specified_state=None if state is None else SimpleNamespace(state=state),
        phi=phi,
    )


def _structure(causes_and_effects, current=(1, 1), num_relations=1, sum_phi=0.5):
    """A stand-in for a cause-effect structure."""
    return SimpleNamespace(
        distinctions=SimpleNamespace(flat=causes_and_effects),
        relations=SimpleNamespace(
            num_relations=lambda: num_relations, sum_phi=lambda: sum_phi
        ),
        sia=SimpleNamespace(
            unit_indices=tuple(range(len(current))), current_state=current
        ),
    )


def _fake_structure(distinction_phis, relation_phi, nodes=(0, 1)):
    """A structure with one first-order distinction per node, and one relation."""
    return _structure(
        [
            _mice(direction, (node,), (node,), (1,), phi)
            for node, phi in zip(nodes, distinction_phis, strict=True)
            for direction in Direction.both()
        ],
        current=(1,) * (max(nodes) + 1),
        sum_phi=relation_phi,
    )


def test_boundary_values_round_apart_but_are_within_tolerance():
    # The premise of the tests below.
    from pyphi import numerics

    precision = config.precision
    assert round(_BELOW, precision) != round(_ABOVE, precision)
    assert numerics.eq(_BELOW, _ABOVE)


def test_structure_signature_equal_across_a_rounding_boundary():
    low = _fake_structure([_BELOW, 0.5], _BELOW)
    high = _fake_structure([_ABOVE, 0.5], _ABOVE)
    signature_low = auto.structure_signature(low)
    signature_high = auto.structure_signature(high)
    assert signature_low == signature_high
    # Equal objects hash equal, so both land in one set or dictionary slot.
    assert hash(signature_low) == hash(signature_high)
    assert len({signature_low, signature_high}) == 1


def test_structures_isomorphic_across_a_rounding_boundary():
    low = _fake_structure([_BELOW, 0.5], _BELOW)
    high = _fake_structure([_ABOVE, 0.5], _ABOVE)
    assert auto.are_structures_isomorphic(low, high)
    # ... and under a relabeling of the nodes.
    swapped = _fake_structure([0.5, _ABOVE], _ABOVE)
    assert auto.are_structures_isomorphic(low, swapped)


def _ring(on_probabilities):
    """Units in a ring. Each reads the one before it, and is ON with probability 0.7 if
    that one is OFF, and with its own probability if that one is ON."""
    n = len(on_probabilities)
    return Substrate.from_factors(
        [np.array([[0.3, 0.7], [1 - p, p]]) for p in on_probabilities],
        [((i - 1) % n,) for i in range(n)],
    )


@pytest.mark.parametrize("n", [3, 8])
def test_symmetries_survive_rounding_error_in_the_tpm(n):
    same_up_to_rounding = [_BELOW if i % 2 else _ABOVE for i in range(n)]
    rotations = {tuple((i + k) % n for i in range(n)) for k in range(n)}
    assert set(auto.substrate_automorphisms(_ring(same_up_to_rounding))) == rotations
    different = [*same_up_to_rounding[:-1], _BOUNDARY + 1e-9]
    assert auto.substrate_automorphisms(_ring(different)) == (tuple(range(n)),)


@pytest.mark.parametrize("n", [3, 8])
def test_substrates_isomorphic_across_a_rounding_boundary(n):
    others = [0.2 + i / 20 for i in range(n - 1)]
    low = _ring([_BELOW, *others])
    high = _ring([*others, _ABOVE])
    assert auto.are_substrates_isomorphic(low, high)
    states = [tuple(int(i == k) for i in range(n)) for k in range(n)]
    assert auto.canonical_state(low, states[0]) == auto.canonical_state(high, states[-1])
    # The same pattern of equal probabilities, with another value.
    assert not auto.are_substrates_isomorphic(low, _ring([*others, _BOUNDARY + 1e-9]))


def test_structure_signature_still_separates_different_phi():
    base = _fake_structure([0.25, 0.5], 0.125)
    different_distinction = _fake_structure([0.25 + 1e-9, 0.5], 0.125)
    different_relation = _fake_structure([0.25, 0.5], 0.125 + 1e-9)
    assert auto.structure_signature(base) != auto.structure_signature(
        different_distinction
    )
    assert auto.structure_signature(base) != auto.structure_signature(different_relation)
    assert not auto.are_structures_isomorphic(base, different_distinction)
    assert not auto.are_structures_isomorphic(base, different_relation)


def test_structure_signature_separates_different_discrete_content():
    base = _fake_structure([0.25, 0.5], 0.125)
    other_nodes = _fake_structure([0.25, 0.5], 0.125, nodes=(0, 2))
    assert auto.structure_signature(base) != auto.structure_signature(other_nodes)


def test_structure_signature_follows_config_precision():
    a = _fake_structure([0.25, 0.5], 0.125)
    b = _fake_structure([0.25 + 1e-10, 0.5], 0.125)
    with config.override(precision=6):
        assert auto.structure_signature(a) == auto.structure_signature(b)
    with config.override(precision=13):
        assert auto.structure_signature(a) != auto.structure_signature(b)


def test_automorphisms_and_canonical_form_scale_on_sparse_rings():
    from pyphi.substrate_generator import build_substrate

    def ring_weights(n):
        return np.roll(np.eye(n), 1, axis=1) + np.roll(np.eye(n), -1, axis=1)

    rng = np.random.default_rng(123)
    # 9-unit asymmetric ring (unique canonical labeling, trivial automorphism group).
    w9 = ring_weights(9)
    w9[0, 1] = 2.0
    s9 = build_substrate("ising", w9, temperature=1.0)
    perm9 = tuple(rng.permutation(9).tolist())
    s9_perm = build_substrate("ising", w9[np.ix_(perm9, perm9)], temperature=1.0)
    assert auto.substrate_automorphisms(s9) == (tuple(range(9)),)
    assert auto.are_substrates_isomorphic(s9, s9_perm)

    # Dense-constructed and sparse-factored substrates canonicalize identically.
    s9_dense = Substrate(s9.joint_tpm(), cm=s9.cm)
    c_fact, p_fact = auto.substrate_canonical_form(s9)
    c_dense, p_dense = auto.substrate_canonical_form(s9_dense)
    assert p_fact == p_dense
    assert c_fact == c_dense
    assert auto.are_substrates_isomorphic(s9_dense, s9_perm)

    # 20-unit symmetric undirected ring (D_20 -> 40 automorphisms, never materializes 2**20).
    w20 = ring_weights(20)
    s20 = build_substrate("ising", w20, temperature=1.0)
    perm20 = tuple(rng.permutation(20).tolist())
    s20_perm = build_substrate("ising", w20[np.ix_(perm20, perm20)], temperature=1.0)
    assert len(auto.substrate_automorphisms(s20)) == 40
    assert auto.are_substrates_isomorphic(s20, s20_perm)
    c20, _ = auto.substrate_canonical_form(s20)
    assert c20.size == 20


def test_substrate_automorphisms_respects_config_precision():
    # Nearly symmetric 2-node substrate differing by 1e-13 between swapped nodes.
    tpm = np.array([[0.2, 0.2], [0.6, 0.4], [0.4, 0.6 + 1e-13], [0.8, 0.8]])
    sub = Substrate(tpm)
    with config.override(precision=12):
        assert set(auto.substrate_automorphisms(sub)) == {(0, 1), (1, 0)}
    with config.override(precision=14):
        assert auto.substrate_automorphisms(sub) == ((0, 1),)


def test_structures_whose_relations_are_listed_or_not_are_compared():
    """A structure is the same whether its relations are listed or only summed."""
    from pyphi import examples

    with config.override(presets.iit4_2023):
        system = examples.basic_system()
        summed = system.ces()
        with config.override(relation_computation="CONCRETE"):
            listed = system.ces()
    assert summed == listed
    for one, other in permutations((summed, listed)):
        assert auto.are_structures_isomorphic(one, other)
        assert auto.structure_signature(one) == auto.structure_signature(other)


@pytest.mark.parametrize(
    "change",
    [
        {"num_relations": 2},
        {"sum_phi": 0.5 + 1e-9},
        {"current": (1, 0)},
        {"effect_phi": 0.7},
        {"mechanism": (0, 1)},
        {"purview": (0,), "state": (1,)},
        {"state": (0, 0)},
    ],
    ids=lambda change: "-".join(change),
)
def test_structures_that_differ_in_one_respect_are_not_isomorphic(change):
    def make(
        current=(1, 1),
        effect_phi=0.6,
        mechanism=(0,),
        purview=(0, 1),
        state=(1, 0),
        **other,
    ):
        """Unit 1 is only in purviews, and φ_d is the φ of the cause."""
        return _structure(
            [
                _mice(Direction.CAUSE, mechanism, (0, 1), (0, 0), current=current),
                _mice(Direction.EFFECT, mechanism, purview, state, effect_phi, current),
            ],
            current=current,
            **other,
        )

    assert auto.are_structures_isomorphic(make(), make())
    assert not auto.are_structures_isomorphic(make(), make(**change))
    assert not auto.are_structures_isomorphic(make(**change), make())


def test_a_structure_without_specified_states_can_be_compared():
    def make(a, b):
        return _structure(
            [
                *(_mice(direction, (a,), (a,), None) for direction in Direction.both()),
                *(
                    _mice(direction, (b,), (0, 1), (int(a), int(b)))
                    for direction in Direction.both()
                ),
            ]
        )

    assert auto.are_structures_isomorphic(make(0, 1), make(1, 0))


def test_states_of_a_unit_can_have_other_names():
    """A unit's states keep one name each in the current state, causes and effects."""

    def make(current, cause, effect):
        states = {Direction.CAUSE: cause, Direction.EFFECT: effect}
        return _structure(
            [
                _mice(direction, (unit,), (0, 1), state, current=current)
                for unit in (0, 1)
                for direction, state in states.items()
            ],
            current=current,
        )

    # Swapping the units and exchanging the states of both turns current (0, 1), cause
    # (0, 0) and effect (1, 0) into current (0, 1), cause (1, 1) and effect (1, 0).
    assert auto.are_structures_isomorphic(
        make((0, 1), (0, 0), (1, 0)), make((0, 1), (1, 1), (1, 0))
    )
    # A cause in which both units are in their current states isn't like one in which
    # neither is.
    assert not auto.are_structures_isomorphic(
        make((1, 1), (0, 0), (1, 1)), make((1, 1), (1, 1), (1, 1))
    )
    # The cause of a unit is its own other state in one, and that of another unit in the
    # other.
    own, others = (
        _structure([_mice(Direction.CAUSE, (0,), (unit,), (0,))]) for unit in (0, 1)
    )
    assert not auto.are_structures_isomorphic(own, others)
    # Exchanging the states 1 and 2 of the first unit, but not its current state 0.
    assert auto.are_structures_isomorphic(
        make((0, 0), (1, 1), (2, 1)), make((0, 0), (2, 1), (1, 1))
    )


def test_structures_that_look_alike_from_each_unit_are_told_apart():
    """Pairs of units form a ring of six in one structure, and two triangles in the other.
    Each unit is in two pairs in both."""

    def make(pairs):
        return _structure(
            [
                _mice(direction, pair, pair, (1, 1), current=(1,) * 6)
                for pair in pairs
                for direction in Direction.both()
            ],
            current=(1,) * 6,
        )

    ring = make([(0, 1), (1, 2), (2, 3), (3, 4), (4, 5), (0, 5)])
    other_ring = make([(0, 3), (1, 3), (1, 5), (2, 5), (2, 4), (0, 4)])
    triangles = make([(0, 1), (1, 2), (0, 2), (3, 4), (4, 5), (3, 5)])
    assert auto.are_structures_isomorphic(ring, other_ring)
    assert not auto.are_structures_isomorphic(ring, triangles)


@pytest.mark.parametrize("seed", range(3))
def test_structures_of_many_units_can_be_compared(seed):
    """This takes little time however the units are numbered."""
    n = 40

    def make(name, phis):
        """A ring, in which the φ values of the mechanisms can differ."""
        return _structure(
            [
                _mice(direction, (name[i],), pair, (1, 1), phi, current=(1,) * n)
                for i, phi in enumerate(phis)
                for direction in Direction.both()
                for pair in [tuple(sorted((name[i], name[(i + 1) % n])))]
            ],
            current=(1,) * n,
        )

    names = np.random.default_rng(seed).permutation(n).tolist()
    same = [0.5] * n
    # Two mechanisms have a smaller φ. Between them are 18 others on the shorter way in
    # one structure, and 19 in the other.
    near, far = ([0.4, *[0.5] * k, 0.4, *[0.5] * (n - k - 2)] for k in (18, 19))
    for phis in (same, near, far):
        assert auto.are_structures_isomorphic(make(range(n), phis), make(names, phis))
    assert not auto.are_structures_isomorphic(make(range(n), near), make(names, far))
