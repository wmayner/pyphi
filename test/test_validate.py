import numpy as np
import pytest

from pyphi import Direction
from pyphi import Substrate
from pyphi import System
from pyphi import exceptions
from pyphi import validate


def test_validate_direction():
    validate.direction(Direction.CAUSE)
    validate.direction(Direction.EFFECT)

    with pytest.raises(ValueError):
        validate.direction("dogeeeee")

    validate.direction(Direction.BIDIRECTIONAL, allow_bi=True)
    with pytest.raises(ValueError):
        validate.direction(Direction.BIDIRECTIONAL)


def test_validate_connectivity_matrix_valid(s):
    assert validate.connectivity_matrix(s.substrate.cm)
    assert validate.connectivity_matrix(s.substrate.cm.astype(bool))
    with pytest.raises(ValueError, match="square"):
        validate.connectivity_matrix(np.ones((2, 3), dtype=bool))


def test_validate_state_length_rejects_unsized_and_accepts_arrays():
    assert validate.state_length((0, 1, 0), 3)
    assert validate.state_length(np.array([0, 1, 0]), 3)
    with pytest.raises(TypeError, match="sequence"):
        validate.state_length((x for x in (0, 1, 0)), 3)  # type: ignore[arg-type]
    with pytest.raises(TypeError, match="sequence"):
        validate.state_length({0, 1, 2}, 3)  # type: ignore[arg-type]


def test_validate_connectivity_matrix_not_square():
    cm = np.random.binomial(1, 0.5, (4, 5))
    with pytest.raises(ValueError):
        assert validate.connectivity_matrix(cm)


def test_validate_connectivity_matrix_not_2D():
    cm = np.arange(8).reshape(2, 2, 2)
    with pytest.raises(ValueError):
        assert validate.connectivity_matrix(cm)


def test_validate_connectivity_matrix_not_binary():
    cm = np.arange(16).reshape(4, 4)
    with pytest.raises(ValueError):
        assert validate.connectivity_matrix(cm)


def test_validate_substrate_wrong_cm_size(s):
    with pytest.raises(ValueError):
        Substrate(s.substrate.joint_tpm(), np.ones(16).reshape(4, 4))


def test_validate_is_substrate(s):
    with pytest.raises(ValueError, match=r"instead\?\)"):
        validate.is_substrate(s)
    validate.is_substrate(s.substrate)


def test_validate_state_no_error_1(s):
    validate.state_reachable(s)


def test_validate_state_error(s):
    with pytest.raises(exceptions.StateUnreachableError):
        state = (0, 1, 0)
        System(s.substrate, state, subset=s.unit_indices)


FIXED = "CONDITION_CURRENT_STATE"
MARGINALIZED = "CAUSAL_MARGINALIZATION"


def test_validate_state_subsystem_unreachable(s):
    """Subsystem-level reachability under CONDITION_CURRENT_STATE: the
    state component must be in the image of the subsystem dynamics with
    the background's past held at its current state.

    For the standard substrate ``s`` in state ``(1, 0, 0)``, the singleton
    subsystem ``{A}`` cannot have A=1 because the conditioned dynamics
    (B=0, C=0) deterministically produce A_next = OR(B,C) = 0. Likewise
    ``{C}`` cannot have C=0 because conditioned C_next = XOR(A=1,B=0) = 1.
    ``{B}`` passes because conditioned B_next = COPY(C=0) = 0 matches B=0.
    """
    with pytest.raises(exceptions.StateUnreachableForwardsError):
        System(s.substrate, s.state, subset=(0,), background_conditioning=FIXED)
    with pytest.raises(exceptions.StateUnreachableForwardsError):
        System(s.substrate, s.state, subset=(2,), background_conditioning=FIXED)
    # No raise for B:
    System(s.substrate, s.state, subset=(1,), background_conditioning=FIXED)


def test_validate_state_subsystem_reachable_under_causal_marginalization(s):
    """Under IIT 4.0 the substrate-level check is sufficient.

    The background's past is weighted by its probability given the current
    state (Albantakis et al. 2023, Eq. 4), not held at its current state,
    so ``{A}`` and ``{C}`` in ``(1, 0, 0)`` have causes.
    """
    for indices in [(0,), (1,), (2,)]:
        System(
            s.substrate, s.state, subset=indices, background_conditioning=MARGINALIZED
        )


def test_validate_state_background_past_differs_from_present():
    """Regression: a state reachable only through a background past that
    differs from the background's present.

    A copies B and B flips (A' = B, B' = NOT B). In state (A=1, B=0) the
    only possible past has B=1. Holding B's past at its present value 0
    makes A=1 unreachable, which is the pathology IIT 4.0 removed (S2 Text,
    "Background Conditions"). Under Eq. 4 the cause of A=1 is certain.
    """
    tpm = np.array([[0, 1], [0, 1], [1, 0], [1, 0]], dtype=float)
    sub = Substrate(tpm)
    state = (1, 0)
    system = System(sub, state, subset=(0,), background_conditioning=MARGINALIZED)
    np.testing.assert_array_equal(
        system.cause_marginal.factor(0).squeeze(), [[0.0, 1.0], [0.0, 1.0]]
    )
    with pytest.raises(exceptions.StateUnreachableForwardsError):
        System(sub, state, subset=(0,), background_conditioning=FIXED)


def _k3_copy_substrate() -> Substrate:
    """k=3 two-node substrate. Node 0 copies node 1's input; node 1 is
    constant 0. So node 0's conditioned dynamics (node 1 fixed at the
    external state) can only output that fixed value."""
    f0 = np.zeros((3, 3, 3))
    f1 = np.zeros((3, 3, 3))
    for a in range(3):
        for b in range(3):
            f0[a, b, b] = 1.0  # node 0 next = node 1's input value
            f1[a, b, 0] = 1.0  # node 1 next = 0 (constant)
    return Substrate(marginals=[f0, f1])


def test_validate_state_subsystem_unreachable_kary():
    """Subsystem-level reachability for a k>2 substrate.

    Full state ``(1, 0)`` is substrate-reachable (a past with node 1 = 1
    produces node-0-next = 1, and node 1 is always 0). But subsystem
    ``{0}`` with node 1 fixed at its observed value 0 can only produce
    node-0-next = 0, so ``proper_state = (1,)`` is unreachable under the
    conditioned dynamics. Under causal marginalization the past with
    node 1 = 1 is the cause, so ``{0}`` is reachable.
    """
    sub = _k3_copy_substrate()
    # Full substrate: reachable, no raise.
    System(sub, (1, 0), subset=(0, 1))
    # Subsystem {0}: node-0 conditioned dynamics cannot produce 1.
    with pytest.raises(exceptions.StateUnreachableForwardsError):
        System(sub, (1, 0), subset=(0,), background_conditioning=FIXED)
    System(sub, (1, 0), subset=(0,), background_conditioning=MARGINALIZED)
    # Subsystem {1}: node 1 is constant 0, so {1}=0 is reachable.
    System(sub, (1, 0), subset=(1,), background_conditioning=FIXED)


def test_unreachable_substrate_state_with_reachable_subset():
    net = Substrate(np.ones([16, 4]))
    # The first two nodes can both be ON, but every predecessor produces
    # (1, 1, 1, 1). Reachability is checked on the full substrate first.
    state = (1, 1, 0, 0)
    with pytest.raises(exceptions.StateUnreachableForwardsError):
        System(net, state, subset=(0, 1))


def test_validate_node_labels():
    validate.unit_labels(["A", "B"], (0, 1))

    with pytest.raises(ValueError):
        validate.unit_labels(["A"], (0, 1))
    with pytest.raises(ValueError):
        validate.unit_labels(["A", "B"], (0,))
    with pytest.raises(ValueError):
        validate.unit_labels(["A", "A"], (0, 1))
    with pytest.raises(ValueError, match="unique"):
        validate.unit_labels(["A", "B"], (0, 0))


@pytest.mark.parametrize(
    "bad_indices",
    [
        (-1, 0),
        (-2, -1),
        (False, True),
        (0.5, 1.5),
        ("x", "y"),
        (None, 1),
    ],
)
def test_validate_unit_labels_rejects_invalid_indices(bad_indices):
    with pytest.raises(ValueError, match="non-negative integers"):
        validate.unit_labels(["A", "B"], bad_indices)


def test_validate_relata_empty():
    with pytest.raises(ValueError):
        validate.relata([])


def test_validate_relata_nonempty():
    validate.relata([object()])


@pytest.mark.parametrize("alphabets", [(2, 2, 2, 2), (2, 3, 2), (3, 3, 3)])
@pytest.mark.parametrize("dense", [False, True])
@pytest.mark.parametrize("stochastic", [False, True])
@pytest.mark.parametrize("force_search", [False, True])
def test_reachability_matches_all_predecessors(
    monkeypatch, alphabets, dense, stochastic, force_search
):
    from itertools import product

    from pyphi.core.tpm import _support
    from pyphi.core.tpm.factored import FactoredTPM

    if force_search:
        monkeypatch.setattr(_support, "_MAX_UNION_SIZE", 1)
    rng = np.random.default_rng(42)
    factors = []
    for unit, k in enumerate(alphabets):
        shape = tuple(
            a if dense or i in (0, unit) else 1 for i, a in enumerate(alphabets)
        )
        entries = np.eye(k)[rng.integers(k, size=shape)]
        if stochastic:
            entries = (entries + np.eye(k)[rng.integers(k, size=shape)]) / 2
        factors.append(entries)
    ft = FactoredTPM(factors, state_space=tuple(tuple(range(k)) for k in alphabets))
    joint = ft.to_joint()
    states = list(product(*(range(a) for a in alphabets)))
    for state in states:
        expected = any(
            all(ft._factor_at(i, prior)[v] > 0 for i, v in enumerate(state))
            for prior in states
        )
        assert validate._state_in_image(ft, state) == expected
        assert validate._state_in_image(joint, state) == expected


@pytest.mark.parametrize("n", [26, 40, 60])
def test_reachability_eliminates_sparse_ring(n):
    from time import perf_counter

    from pyphi import config

    # A ring of XOR gates admits exactly the even-parity outputs.
    factors = []
    for i in range(n):
        shape = [2 if j in (i, (i - 1) % n) else 1 for j in range(n)]
        shape.append(2)
        factors.append(np.eye(2)[[[0, 1], [1, 0]]].reshape(shape))
    identity = np.eye(n, dtype=int)
    substrate = Substrate(marginals=factors, cm=identity | np.roll(identity, 1, axis=1))
    with config.override(validate_system_states=True):
        start = perf_counter()
        System(
            substrate, (0,) * n, subset=(0, 1, 2), background_conditioning=MARGINALIZED
        )
        with pytest.raises(exceptions.StateUnreachableForwardsError):
            System(
                substrate,
                (1,) + (0,) * (n - 1),
                subset=(0, 1, 2),
                background_conditioning=MARGINALIZED,
            )
        assert perf_counter() - start < 0.2


@pytest.mark.parametrize("background", [FIXED, MARGINALIZED])
def test_positive_probability_underflow_is_reachable(background):
    factors = [np.array([1.0, 1e-200]).reshape((1, 1, 2)) for _ in range(2)]
    system = System(
        Substrate(marginals=factors), (1, 1), background_conditioning=background
    )
    validate.state_reachable(system)


def test_compact_factor_parent_order_and_high_unit_indices():
    # Factors use their declared parent order, including parent IDs beyond
    # NumPy's dimension limit. Units 1 and 69 require the same ternary input.
    class Compact:
        def parents(self, i):
            return (69, 68) if i in (1, 69) else ()

        def compact_factor(self, i):
            if i in (1, 69):
                a, b = np.indices((3, 2))
                return np.eye(3)[(a + b) % 3]
            return np.array([1.0, 0.0])

        def factor(self, _i):
            raise AssertionError("inflated a compact factor")

    state = [0] * 70
    state[1] = state[69] = 2
    assert validate._state_in_image(Compact(), state)
    state[1] = 0
    assert not validate._state_in_image(Compact(), state)
