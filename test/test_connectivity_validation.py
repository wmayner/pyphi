"""A connectivity matrix must have every connection that the probabilities imply.

If it omits one, PyPhi would average over the states of that input, and φ would be that
of another network. Connections that have no effect are allowed.
"""

from __future__ import annotations

import numpy as np
import pytest

from pyphi import Substrate
from pyphi import System
from pyphi import config
from pyphi import convert
from pyphi import examples
from pyphi import numerics
from pyphi.conf import presets
from pyphi.core.tpm.factored import FactoredTPM
from pyphi.utils import all_states
from test.conftest import IIT_4_CONFIG


@pytest.fixture(autouse=True)
def _pin_iit4_2023():
    """Pin the 2023/GID formalism for this module, so φ assertions do not
    depend on the ambient default. Tests that need another formalism override
    it locally with a ``with`` block, which nests inside this pin."""
    with IIT_4_CONFIG:
        yield


# ============== Substrate builders (convention-safe via update functions) ==============


def _deterministic_substrate(alphabet, update, cm=None, state_space=None):
    """Build a deterministic substrate from per-node update functions.

    Each ``update[i]`` maps a full state tuple to node ``i``'s next value.
    Building factors by indexing ``np.ndindex`` sidesteps state-ordering
    conventions, so an axis/endianness bug cannot hide here.
    """
    marginals = []
    for i, k in enumerate(alphabet):
        factor = np.zeros((*alphabet, k))
        for st in np.ndindex(*alphabet):
            factor[(*st, update[i](*st))] = 1.0
        marginals.append(factor)
    if state_space is None:
        state_space = tuple(tuple(range(k)) for k in alphabet)
    return Substrate(marginals=marginals, state_space=state_space, cm=cm)


def _mutual_copy(cm=None):
    """2-node binary mutual-copy loop: node0' = node1, node1' = node0.

    Fully integrated; true edge set is the off-diagonal ``[[0, 1], [1, 0]]``.
    """
    return _deterministic_substrate(
        (2, 2),
        (lambda _s0, s1: s1, lambda s0, _s1: s0),
        cm=cm,
    )


# ============== A missing connection is an error ==============


def test_the_error_lists_the_missing_connections_by_label():
    network = examples.basic_substrate()
    omitted = np.array(network.cm)
    omitted[2, [0, 1]] = 0
    with pytest.raises(
        ValueError, match="under-specified: it omits C -> A, C -> B, which"
    ):
        Substrate(network.tpm, cm=omitted, unit_labels=("A", "B", "C"))


def test_the_error_says_that_a_matrix_is_transposed():
    chain = np.array([[0, 1, 0], [0, 0, 1], [0, 0, 0]])
    tpm = [(0.5, a, b) for a, b, _ in all_states(3)]
    assert np.array_equal(Substrate(tpm, cm=chain).cm, chain)
    with pytest.raises(ValueError, match=r"give `cm\.T`"):
        Substrate(tpm, cm=chain.T)
    with pytest.raises(ValueError, match="leave out `cm=`"):
        Substrate(tpm, cm=np.zeros((3, 3)))


def test_under_specified_error_names_a_remedy_that_works():
    """The error points at the config option, not at a Substrate keyword."""
    under_spec = np.array([[0, 0], [1, 0]])
    with pytest.raises(ValueError) as excinfo:
        _mutual_copy(cm=under_spec)
    message = str(excinfo.value)
    assert "pyphi.config.validate_connectivity = False" in message
    config.validate_connectivity = False
    try:
        assert _mutual_copy(cm=under_spec) is not None
    finally:
        config.validate_connectivity = True


def test_an_omitted_input_is_averaged_over():
    """It is not held in its current state, although that is what happens to units
    outside the system."""
    on = np.empty((2, 2, 2, 3))
    for a, b, c in np.ndindex(2, 2, 2):
        on[a, b, c] = [0.1 + 0.2 * b + 0.6 * c, 0.2 + 0.6 * a, 0.3 + 0.4 * c]
    without = Substrate(on).lesion([(2, 0)])
    with config.override(validate_connectivity=False):
        omitted = Substrate(on, cm=[[0, 1, 0], [1, 0, 0], [0, 0, 1]])
    assert not omitted.tpm.infer_cm()[2, 0]
    for state in [(1, 1, 0), (1, 1, 1)]:
        system = System(omitted, state, subset=(0, 1))
        repertoire = system.effect_repertoire((1,), (0,)).ravel()
        assert repertoire == pytest.approx([0.4, 0.6])
        expected = System(without, state, subset=(0, 1)).sia().phi
        assert numerics.is_positive(expected)
        assert system.sia().phi == expected


def test_under_specified_cm_undercounts_phi():
    """With validation off, omitting a real edge silently under-counts φ.

    The correct (and over-specified all-ones) CM
    integrate to φ = 2.0, but omitting edge 0 -> 1 collapses φ to 0.
    """
    state = (1, 1)
    with config.override(validate_connectivity=False):
        all_ones = _mutual_copy(cm=np.ones((2, 2), dtype=int))
        true_cm = _mutual_copy(cm=np.array([[0, 1], [1, 0]]))
        under = _mutual_copy(cm=np.array([[0, 0], [1, 0]]))

        phi_all_ones = System(all_ones, state, subset=all_ones.unit_indices).sia().phi
        phi_true = System(true_cm, state, subset=true_cm.unit_indices).sia().phi
        phi_under = System(under, state, subset=under.unit_indices).sia().phi

        # Over-specification does not change φ: all-ones == true CM.
        assert numerics.eq(phi_all_ones, phi_true)
        # Under-specification strictly under-counts φ.
        assert numerics.is_positive(phi_true - phi_under)


# ============== Over-specification stays legal ==============


def test_over_specified_cm_allowed():
    """A CM declaring more edges than the TPM implies is accepted."""
    # gomez has a sparse true structure but its default CM is all-ones.
    examples.gomez_p53_mdm2_substrate()  # must not raise

    # Explicit over-specification on a binary net: true edges are off-diagonal,
    # declared CM adds non-existent self-loops.
    _mutual_copy(cm=np.ones((2, 2), dtype=int))  # must not raise


# ============== Opt-out + config plumbing ==============


def test_opt_out_allows_under_specified():
    """``validate_connectivity=False`` restores permissive construction."""
    under_spec = np.array([[0, 0], [1, 0]])
    with config.override(validate_connectivity=False):
        assert _mutual_copy(cm=under_spec) is not None


def test_validate_connectivity_default_on():
    assert config.infrastructure.validate_connectivity is True


def test_validate_connectivity_round_trips_through_override():
    with config.override(validate_connectivity=False):
        assert config.infrastructure.validate_connectivity is False
    assert config.infrastructure.validate_connectivity is True


def test_validate_connectivity_rejects_non_bool():
    with (
        pytest.raises((ValueError, TypeError)),
        config.override(validate_connectivity="yes"),
    ):
        pass


# ============== k-ary soundness (the binary-only trap) ==============


def _ternary_edge_only_at_2(cm=None):
    """2-node substrate: node0 ternary & constant; node1 binary, depends on
    node0 *only* via the difference between node0 = 0 and node0 = 2.

    A binary-only edge test (comparing only state 0 vs state 1 of the source)
    would miss edge 0 -> 1 entirely; the correct k-ary test catches it.
    """
    f0 = np.zeros((3, 2, 3))
    f0[..., 0] = 1.0  # node0 constant at state 0 (no inputs)
    f1 = np.zeros((3, 2, 2))
    f1[0, :, :] = [0.5, 0.5]  # node0 == 0
    f1[1, :, :] = [0.5, 0.5]  # node0 == 1 (identical to == 0)
    f1[2, :, :] = [0.9, 0.1]  # node0 == 2 (differs -> real edge 0 -> 1)
    return Substrate(
        marginals=[f0, f1],
        state_space=((0, 1, 2), (0, 1)),
        cm=cm,
    )


def test_kary_edge_visible_only_at_state_2_is_caught():
    """Validation rejects a CM omitting an edge a binary-only check would miss."""
    under_spec = np.zeros((2, 2), dtype=int)  # declares no edges; true: 0 -> 1
    with pytest.raises(ValueError, match=r"(?i)connectivity|edge|under"):
        _ternary_edge_only_at_2(cm=under_spec)


# ============== A1 regression: weakly-stochastic edge must be detected ==============


def test_weakly_stochastic_edge_detected():
    """A small-but-real dependence (~1e-6) is detected as an edge.

    Guards against using ``np.allclose`` with its default ``rtol=1e-5``, which
    would swallow a dependence below the relative tolerance and miss the edge —
    exactly the under-specification this validator must catch.
    """
    eps = 1e-6
    f0 = np.zeros((2, 2, 2))
    f0[..., 0] = 1.0  # node0 constant (no inputs)
    f1 = np.zeros((2, 2, 2))
    f1[0, :, :] = [0.5, 0.5]
    f1[1, :, :] = [0.5 - eps, 0.5 + eps]  # tiny real dependence on node0
    sub = FactoredTPM(factors=[f0, f1], state_space=((0, 1), (0, 1)))
    inferred = sub.infer_cm()
    assert inferred[0, 1] == 1  # edge 0 -> 1 detected despite tiny magnitude


# ============== The connections in a state-by-state table ==============


def _sparse_network(n, seed):
    """Return random connections, and a state-by-unit TPM that depends on all of them."""
    rng = np.random.default_rng([n, seed])
    cm = (rng.random((n, n)) < 0.4).astype(int)
    on = [rng.uniform(0.1, 0.9, tuple(cm[:, unit] + 1)) for unit in range(n)]
    return cm, np.stack([np.broadcast_to(p, (2,) * n) for p in on], axis=-1)


@pytest.mark.parametrize("n", [2, 3, 5, 7])
def test_a_state_by_state_table_has_only_the_real_connections(n):
    """A unit's probabilities are sums of rounded products, which can differ in their
    last digits where they should be equal."""
    for seed in range(8):
        cm, tpm = _sparse_network(n, seed)
        table = convert.state_by_unit2state_by_state(tpm)
        np.testing.assert_array_equal(Substrate(table).tpm.infer_cm(), cm)


@pytest.mark.parametrize("preset", [presets.iit3, presets.iit4_2023, presets.iit4_2026])
def test_phi_is_zero_for_a_state_by_state_table_with_a_missing_connection(preset):
    """The second unit depends only on itself."""
    tpm = np.array([[0.2, 0.2], [0.4, 0.2], [0.8, 0.4], [0.7, 0.4]])
    with config.override(**preset):
        table = convert.state_by_unit2state_by_state(tpm)
        assert Substrate(table).sia((0, 0)).phi == 0


def test_a_rounded_state_by_state_table_has_only_the_real_connections():
    """The precision that accepts rounded entries covers the differences they make."""
    for seed in range(8):
        cm, tpm = _sparse_network(3, seed)
        table = convert.state_by_unit2state_by_state(tpm).round(6)
        table /= table.sum(axis=1, keepdims=True)
        with config.override(precision=2):
            np.testing.assert_array_equal(Substrate(table).tpm.infer_cm(), cm)


# ============== FactoredTPM.infer_cm unit tests ==============


def test_infer_cm_mutual_copy():
    """A pair of mutually copying binary nodes yields the off-diagonal cm."""
    sub = _mutual_copy()
    assert np.array_equal(sub.tpm.infer_cm(), np.array([[0, 1], [1, 0]]))


def test_infer_cm_heterogeneous_alphabet_gomez():
    """infer_cm recovers the known sparse structure of the (3,2,2) p53 net.

    From the Table-3 update functions: P' depends on Mn; Mc' on P; Mn' on P and
    Mc. Node order (P, Mc, Mn) -> edges P->Mc, P->Mn, Mc->Mn, Mn->P.
    """
    sub = examples.gomez_p53_mdm2_substrate()
    expected = np.array(
        [
            [0, 1, 1],  # P -> Mc, P -> Mn
            [0, 0, 1],  # Mc -> Mn
            [1, 0, 0],  # Mn -> P
        ]
    )
    assert np.array_equal(sub.tpm.infer_cm(), expected)


def test_infer_cm_size_one_axis_is_non_input():
    """A genuine size-1 input axis yields no edge (no crash, no false edge)."""
    f0 = np.zeros((1, 2, 2))  # node0: axis0 size-1 (non-input), depends on node1
    f0[0, 0, :] = [1.0, 0.0]
    f0[0, 1, :] = [0.0, 1.0]  # varies along axis1 -> edge 1 -> 0
    f1 = np.zeros((1, 2, 2))  # node1: constant (no inputs)
    f1[..., 0] = 1.0
    sub = FactoredTPM(factors=[f0, f1], state_space=((0, 1), (0, 1)))
    inferred = sub.infer_cm()
    assert inferred[0, 0] == 0  # size-1 axis -> no self-edge
    assert inferred[1, 0] == 1  # edge 1 -> 0
    assert inferred[0, 1] == 0
    assert inferred[1, 1] == 0


def test_infer_cm_detects_self_loop():
    """A node depending on its own previous state is a diagonal edge."""
    sub = _deterministic_substrate((2, 2), (lambda s0, _s1: s0, lambda _s0, s1: s1))
    inferred = sub.tpm.infer_cm()
    assert inferred[0, 0] == 1  # node0 copies itself
    assert inferred[1, 1] == 1  # node1 copies itself
    assert inferred[0, 1] == 0
    assert inferred[1, 0] == 0
