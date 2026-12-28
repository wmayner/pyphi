import pickle
from itertools import permutations

import numpy as np
import pytest
from hypothesis import given
from hypothesis import settings
from hypothesis import strategies as st

from pyphi import Direction
from pyphi import Substrate
from pyphi import System
from pyphi import automorphism as auto
from pyphi import config
from pyphi.conf import presets
from pyphi.partition import system_partitions
from pyphi.relations import NullRelations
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
    _, tables = auto._essential_factors(es.and_xor_substrate().factored_tpm, 13)
    assert all(table.dtype == np.dtype("<i8") for table in tables)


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


def test_exchanging_units_exchanges_the_partitions_of_tied_states():
    """A symmetry turns one tied state into another, so also the cut reported for it."""
    # Each unit is 1 if both had the same state, so 0, 0 follows from 1, 0 and from 0, 1.
    system = System(Substrate([[1, 1], [0, 0], [0, 0], [1, 1]]), (0, 0))
    with config.override(
        **presets.iit4_2023, mip_tie_resolution=("NORMALIZED_PHI", "PARTITION_LEX")
    ):
        mip = system.find_mip(Direction.CAUSE, (0, 1), (0, 1))
    cuts = {
        tie.specified_state.state: tie.partition.removed_edges()
        for tie in mip.state_ties
    }
    assert set(cuts) == {(1, 0), (0, 1)}
    assert cuts[1, 0] == {(1 - a, 1 - b) for a, b in cuts[0, 1]}


def test_the_order_for_tied_partitions_is_found_once_and_only_if_needed(monkeypatch):
    """It takes long to find, and most searches never compare tied partitions."""
    found = []
    find = auto._canonical_frame_perms

    def finding(*args, **kwargs):
        found.append(find(*args, **kwargs))
        return found[-1]

    monkeypatch.setattr(auto, "_canonical_frame_perms", finding)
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
    assert auto.structure_signature(ces, inverse) == auto.structure_signature(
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
    config.numerics.precision decimals, not a hardcoded 12: a 1e-13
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


def _fake_structure(distinction_phis, relation_phi, nodes=(0, 1)):
    """A minimal stand-in for a cause-effect structure: one first-order
    distinction per node and one relation among them, with the given φ."""
    from types import SimpleNamespace

    def distinction(node, phi):
        mice = SimpleNamespace(
            purview=(node,),
            phi=phi,
            specified_state=SimpleNamespace(purview=(node,), state=(1,)),
        )
        return SimpleNamespace(
            mechanism=(node,),
            mechanism_state=(1,),
            phi=phi,
            mice=lambda _direction: mice,
        )

    distinctions = [
        distinction(node, phi) for node, phi in zip(nodes, distinction_phis, strict=True)
    ]
    return SimpleNamespace(
        distinctions=distinctions,
        relations=SimpleNamespace(num_relations=lambda: 1, sum_phi=lambda: relation_phi),
        sia=SimpleNamespace(unit_indices=tuple(nodes)),
    )


def test_boundary_values_round_apart_but_are_within_tolerance():
    # The premise of the tests below.
    from pyphi import numerics

    precision = config.numerics.precision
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

    with config.override(**presets.iit4_2023):
        system = examples.basic_system()
        summed = system.ces()
        with config.override(relation_computation="CONCRETE"):
            listed = system.ces()
    assert summed == listed
    for one, other in permutations((summed, listed)):
        assert auto.are_structures_isomorphic(one, other)
        assert auto.structure_signature(one) == auto.structure_signature(other)


def test_are_structures_isomorphic_handles_mixed_none_and_concrete_specified_states():
    from types import SimpleNamespace

    def make_ces(order):
        a, b = order
        d1 = SimpleNamespace(
            mechanism=(a,),
            mechanism_state=(1,),
            phi=0.5,
            mice=lambda _d: SimpleNamespace(purview=(a,), phi=0.5, specified_state=None),
        )
        d2 = SimpleNamespace(
            mechanism=(b,),
            mechanism_state=(1,),
            phi=0.5,
            mice=lambda _d: SimpleNamespace(
                purview=(a, b),
                phi=0.5,
                specified_state=SimpleNamespace(purview=(a, b), state=(0, 1)),
            ),
        )
        return SimpleNamespace(
            distinctions=[d1, d2],
            relations=NullRelations(),
            sia=SimpleNamespace(unit_indices=tuple(sorted(order))),
        )

    assert auto.are_structures_isomorphic(make_ces((0, 1)), make_ces((1, 0)))


def test_are_structures_isomorphic_allows_consistent_per_unit_state_relabelings():
    """Unit permutation + consistent per-unit state bijection equates relabeled
    structures while rejecting structures whose temporal state equality differs."""
    from types import SimpleNamespace

    def make_ces(current, cause, effect, nodes=(0, 1)):
        def dist(u):
            return SimpleNamespace(
                mechanism=(u,),
                mechanism_state=(current[u],),
                phi=0.5,
                mice=lambda d: SimpleNamespace(
                    purview=nodes,
                    phi=0.5,
                    specified_state=SimpleNamespace(
                        purview=nodes,
                        state=cause if d.name == "CAUSE" else effect,
                    ),
                ),
            )

        return SimpleNamespace(
            distinctions=[dist(u) for u in nodes],
            relations=NullRelations(),
            sia=SimpleNamespace(unit_indices=nodes, current_state=current),
        )

    # Swapping units 0<->1 and flipping both units' states maps
    # current=(0, 1), cause=(0, 0), effect=(1, 0) onto
    # current=(0, 1), cause=(1, 1), effect=(1, 0).
    a = make_ces((0, 1), (0, 0), (1, 0))
    b = make_ces((0, 1), (1, 1), (1, 0))
    assert auto.are_structures_isomorphic(a, b)
    assert not auto.are_structures_isomorphic(a, b, state_relabeling=False)

    # Temporal identity (cause == current vs cause != current) is invariant:
    # at current=(1, 1), cause=(0, 0) (both flipped) cannot match cause=(1, 1) (both kept).
    c1 = make_ces((1, 1), (0, 0), (1, 1))
    c2 = make_ces((1, 1), (1, 1), (1, 1))
    assert not auto.are_structures_isomorphic(c1, c2)

    # Ternary (k-ary) state relabeling: swapping labels 1 <-> 2 on unit 0
    # while preserving current state 0; unit 1 has cause == effect == 1 so no
    # unit permutation alone equates k1 and k2.
    k1 = make_ces((0, 0), (1, 1), (2, 1))
    k2 = make_ces((0, 0), (2, 1), (1, 1))
    assert auto.are_structures_isomorphic(k1, k2)
    assert not auto.are_structures_isomorphic(k1, k2, state_relabeling=False)
