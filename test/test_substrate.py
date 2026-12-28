import numpy as np
import pytest

import pyphi
from pyphi import Direction
from pyphi import System
from pyphi import config
from pyphi import examples
from pyphi import exceptions
from pyphi import substrate as substrate_mod
from pyphi.substrate import Substrate


@pytest.fixture()
def substrate():
    size = 3
    tpm = np.ones([2] * size + [size]).astype(float) / 2
    return Substrate(tpm)


def test_substrate_init_validation(substrate):
    with pytest.raises(ValueError):
        # Totally wrong shape
        tpm = np.arange(3).astype(float)
        Substrate(tpm)
    with pytest.raises(ValueError):
        # Non-binary nodes (4 states)
        tpm = np.ones((4, 4, 4, 3)).astype(float)
        Substrate(tpm)

    # Conditionally dependent
    # fmt: off
    tpm = np.array([
            [1, 0.0, 0.0, 0],
            [0, 0.5, 0.5, 0],
            [0, 0.5, 0.5, 0],
            [0, 0.0, 0.0, 1],
    ])
    # fmt: on
    with config.override(validate_conditional_independence=False):
        Substrate(tpm)
    with (
        config.override(validate_conditional_independence=True),
        pytest.raises(exceptions.ConditionallyDependentError),
    ):
        Substrate(tpm)


def test_substrate_rejects_2d_tpm_with_wrong_row_count():
    # 8 rows with 2 columns is not a state-by-unit TPM (2 binary nodes need
    # 2**2 = 4 rows); the reshape heuristic previously re-associated it into
    # a scrambled 2-unit substrate.
    rng = np.random.default_rng(0)
    bad = rng.random((8, 2))
    bad = bad / bad.sum(axis=1, keepdims=True)
    with pytest.raises(ValueError, match=r"2\*\*2 = 4 rows"):
        Substrate(bad)


def test_substrate_2d_tpm_shape_controls():
    # Valid 4x2 binary state-by-unit is accepted with the correct size.
    good = np.array([[0.0, 0.0], [1.0, 0.0], [0.0, 1.0], [1.0, 1.0]])
    assert Substrate(good).size == 2
    # A 2-D array for a non-binary alphabet still raises.
    with pytest.raises(ValueError):
        Substrate(np.zeros((9, 2)), alphabet=3)


def test_substrate_creates_fully_connected_cm_by_default():
    tpm = np.zeros((2 * 2 * 2, 3))
    substrate = Substrate(tpm, cm=None)
    target_cm = np.ones((3, 3))
    assert np.array_equal(substrate.cm, target_cm)


def test_potential_purviews(s):
    mechanism = (0,)
    # Tuples, so a caller can't change what the next call returns.
    causes = s.substrate.potential_purviews(Direction.CAUSE, mechanism)
    assert causes == ((1,), (2,), (1, 2))
    assert s.substrate.potential_purviews(Direction.EFFECT, mechanism) == ((2,),)


def test_node_labels(standard):
    labels = ("A", "B", "C")
    substrate = Substrate(standard.joint_tpm(), unit_labels=labels)
    assert substrate.unit_labels.labels == labels

    labels = ("A", "B")  # Too few labels
    with pytest.raises(ValueError):
        Substrate(standard.joint_tpm(), unit_labels=labels)

    # Auto-generated labels
    substrate = Substrate(standard.joint_tpm(), unit_labels=None)
    assert substrate.unit_labels.labels == ("u0", "u1", "u2")


def test_num_states(standard):
    assert standard.num_states == 8


def test_repr(standard):
    print(repr(standard))


def test_str(standard):
    print(str(standard))


def test_len(standard):
    assert len(standard) == 3


def test_size(standard):
    assert standard.size == 3


class _StubSia:
    """Minimal SIA stub for iit3_exclusion_cascade tests.

    Supports ``phi`` (for tier grouping) and ``unit_indices`` (for
    overlap detection and the cascade key). ``__lt__`` keys on
    ``(phi, unit_indices)`` so sorted(...) produces a deterministic
    ordering.
    """

    def __init__(self, phi, unit_indices):
        self.phi = phi
        self.unit_indices = tuple(unit_indices)

    def __lt__(self, other):
        return (self.phi, self.unit_indices) < (other.phi, other.unit_indices)

    def __repr__(self):
        return f"_StubSia(phi={self.phi}, unit_indices={self.unit_indices})"


def _iit3_cascade(sias):
    """Run the IIT 3.0 cascade over stub SIAs; return the accepted SIAs."""
    from pyphi.condensation import Candidate
    from pyphi.condensation import iit3_exclusion_cascade

    candidates = [
        Candidate(
            footprint=frozenset(sia.unit_indices),
            phi=float(sia.phi),
            sia_provider=lambda sia=sia: sia,
            system_provider=lambda: None,
        )
        for sia in sias
    ]
    outcome = iit3_exclusion_cascade(candidates)
    return [candidate.sia_provider() for candidate in outcome.accepted]


def test_iit3_cascade_single_tier_non_overlapping_accepts_all():
    """Tied phi, non-overlapping units: both accepted as complexes."""
    a = _StubSia(phi=1.0, unit_indices=(0, 1))
    b = _StubSia(phi=1.0, unit_indices=(2, 3))
    result = _iit3_cascade(sorted([a, b], reverse=True))
    assert set(result) == {a, b}


def test_iit3_cascade_single_tier_overlapping_yields_no_complex():
    """Tied phi, overlapping units: indeterminate clique, no complex."""
    a = _StubSia(phi=1.0, unit_indices=(0, 2))
    b = _StubSia(phi=1.0, unit_indices=(1, 2))
    result = _iit3_cascade(sorted([a, b], reverse=True))
    assert result == []


def test_iit3_cascade_multi_tier_lower_phi_accepted_when_higher_is_indeterminate():
    """If the top tier is indeterminate, the next tier still gets evaluated."""
    a = _StubSia(phi=2.0, unit_indices=(0, 2))
    b = _StubSia(
        phi=2.0, unit_indices=(1, 2)
    )  # ties with a; overlaps; clique indeterminate
    c = _StubSia(
        phi=1.0, unit_indices=(0, 1)
    )  # different tier; the indeterminate clique
    # didn't cover any units (no winner accepted),
    # so c is evaluated and accepted.
    result = _iit3_cascade(sorted([a, b, c], reverse=True))
    assert result == [c]


def test_iit3_cascade_solo_candidate_accepted():
    """A solo high-phi SIA is accepted without ambiguity."""
    a = _StubSia(phi=3.0, unit_indices=(0, 1, 2))
    result = _iit3_cascade([a])
    assert result == [a]


def test_iit3_cascade_empty_input_returns_empty():
    """No candidates → no complexes."""
    result = _iit3_cascade([])
    assert result == []


def test_complexes_dispatches_to_iit3_cascade_under_iit3_version():
    """Integration: complexes() routes IIT_3_0 through _iit3_exclusion_cascade.

    Worked example: ``basic_substrate`` at ``current_state=(0,0,1)`` has
    two SIAs over ``(1,2)`` and ``(0,2)`` tied at ``phi=1.0`` that
    overlap on node 2 — these form one indeterminate clique, so the
    top tier produces no complex. The cascade then continues to the
    next tier, where the full subsystem ``(0,1,2)`` at ``phi=0.1875``
    has no overlap with the (empty) covered set and is accepted as
    the sole complex. This mirrors IIT 4.0's exclusion-cascade
    behavior: indeterminate cliques skip without poisoning their
    overlap region.
    """
    from pyphi import examples
    from pyphi.conf import presets

    substrate = examples.basic_substrate()
    state = (0, 0, 1)
    with config.override(**presets.iit3):
        result = substrate_mod.complexes(substrate, state)
    assert len(result) == 1
    assert tuple(result[0].unit_indices) == (0, 1, 2)
    assert abs(float(result[0].phi) - 0.1875) < 1e-4


def test_greedy_condensation_no_longer_exists():
    """_greedy_condensation was unreachable after the dispatch change; removed."""
    assert not hasattr(substrate_mod, "_greedy_condensation")


def _sigmoid_substrate(W):
    """A substrate whose TPM is a sigmoid of the weight matrix ``W``."""
    n = W.shape[0]
    idx = np.arange(2**n)
    bits = ((idx[:, None] >> (n - 1 - np.arange(n))) & 1).astype(np.int8)
    tpm = (1 / (1 + np.exp(-((2 * bits - 1.0) @ W)))).reshape((2,) * n + (n,))
    return Substrate(tpm, cm=(W != 0).astype(int))


def _dense_and_sparse_weights(n, seed=0):
    rng = np.random.default_rng(seed)
    dense = rng.normal(size=(n, n))
    sparse = dense.copy()
    sparse[np.abs(sparse) < 0.7] = 0.0
    return dense, sparse


def test_potential_purviews_max_order_matches_filtered_unbounded():
    import itertools

    n = 6
    for W in _dense_and_sparse_weights(n):
        sub = _sigmoid_substrate(W)
        mechanisms = [m for r in (1, 2, 3) for m in itertools.combinations(range(n), r)]
        for direction in (Direction.CAUSE, Direction.EFFECT):
            for mechanism in mechanisms:
                unbounded = sub.potential_purviews(direction, mechanism)
                for max_order in (1, 2, None):
                    bounded = sub.potential_purviews(
                        direction, mechanism, max_order=max_order
                    )
                    if max_order is None:
                        assert bounded == unbounded
                    else:
                        expected = tuple(p for p in unbounded if len(p) <= max_order)
                        assert bounded == expected


@config.override(cache_potential_purviews=True)
def test_potential_purviews_max_order_never_aliases_cache():
    """A bounded call must never poison the cache for an unbounded caller,
    in either call order."""
    W, _ = _dense_and_sparse_weights(5, seed=42)
    system = System(_sigmoid_substrate(W), (0,) * 5)

    # Bounded first, then unbounded: the unbounded caller sees every purview.
    bounded = system.potential_purviews(Direction.CAUSE, (0,), max_order=1)
    unbounded = system.potential_purviews(Direction.CAUSE, (0,))
    assert all(len(p) <= 1 for p in bounded)
    assert any(len(p) > 1 for p in unbounded)
    assert bounded == tuple(p for p in unbounded if len(p) <= 1)

    # Unbounded first, then bounded: the bounded caller sees the smaller ones.
    full = system.potential_purviews(Direction.EFFECT, (0, 1))
    capped = system.potential_purviews(Direction.EFFECT, (0, 1), max_order=1)
    assert any(len(p) > 1 for p in full)
    assert capped == tuple(p for p in full if len(p) <= 1)


def test_conditional_independence_gate_uses_configured_precision():
    """The state-by-state conditional-independence check runs at
    config.numerics.precision (absolute), not numpy's loose defaults: a
    1e-6 dependence is rejected at the default precision."""
    import numpy as np
    import pytest

    from pyphi.exceptions import ConditionallyDependentError
    from pyphi.substrate import Substrate

    # Independent 2-unit sbs TPM (product of per-unit distributions)...
    p0 = np.array([0.3, 0.7])
    p1 = np.array([0.6, 0.4])
    rows = np.outer([1, 1, 1, 1], np.kron(p1, p0))  # little-endian joint
    # ...with a small non-factorizable perturbation.
    eps = 1e-6
    rows[0] = rows[0] + np.array([eps, -eps, -eps, eps])
    with pytest.raises(ConditionallyDependentError):
        Substrate(rows)


class TestInactivate:
    def test_matches_manual_conditioning(self):
        substrate = examples.iit4_2023_fig7_substrate()
        cm = np.array(substrate.cm)
        cm[4, :] = 0  # a frozen unit's input axis is constant: no dependence
        manual = Substrate.from_factored(
            substrate.factored_tpm.condition({4: 0}),
            cm=cm,
            unit_labels=("A", "B", "C", "D", "E"),
        )
        assert substrate.inactivate({4: 0}) == manual
        assert substrate.inactivate({"E": 0}) == manual

    def test_labels_preserved(self):
        substrate = examples.iit4_2023_fig7_substrate()
        assert tuple(substrate.inactivate({"E": 0}).unit_labels) == tuple(
            substrate.unit_labels
        )

    def test_frozen_unit_no_longer_inputs_to_others(self):
        substrate = examples.iit4_2023_fig7_substrate()
        cm = np.asarray(substrate.inactivate({"E": 0}).cm)
        assert not cm[4, :4].any()

    def test_unknown_unit_and_bad_state_raise(self):
        substrate = examples.iit4_2023_fig7_substrate()
        with pytest.raises((ValueError, KeyError)):
            substrate.inactivate({"Z": 0})
        with pytest.raises(ValueError):
            substrate.inactivate({"E": 2})

    def test_fig7c_reproduces_through_the_method(self):
        """Albantakis et al. (2023) Fig 7C: with E inactivated the complex
        shrinks to {A, B, C, D} (see test_paper_reproduction.py)."""
        assert examples.iit4_2023_fig7_inactivated_substrate() == (
            examples.iit4_2023_fig7_substrate().inactivate({"E": 0})
        )


def test_candidates_may_be_subsets_by_index_or_label():
    from pyphi.conf import presets

    substrate = examples.iit4_2023_fig1a_substrate()
    state = (1, 0, 0)
    with config.override(**presets.iit4_2023):
        by_index = substrate.all_sias(state, candidates=[(0, 1), (0, 1, 2)])
        by_label = substrate.all_sias(state, candidates=[("A", "B"), ("A", "B", "C")])
        direct = [substrate.sia(state, subset=s) for s in [(0, 1), (0, 1, 2)]]
    assert [s.phi for s in by_index] == [s.phi for s in direct]
    assert [s.phi for s in by_label] == [s.phi for s in direct]


@pytest.mark.parametrize("flat", [(0, 1), ("A", "B")])
def test_a_flat_subset_is_one_candidate(flat):
    substrate = examples.iit4_2023_fig1a_substrate()
    with config.override(**pyphi.iit4_2026):
        sias = substrate.all_sias((1, 0, 0), candidates=flat)
    assert [s.unit_indices for s in sias] == [(0, 1)]


@pytest.mark.parametrize("candidates", ["AB", "all"])
def test_a_string_of_candidates_is_rejected(candidates):
    substrate = examples.iit4_2023_fig1a_substrate()
    with pytest.raises(TypeError, match="collection of subsets"):
        substrate.complexes((1, 0, 0), candidates=candidates)


def test_a_string_subset_is_rejected():
    substrate = examples.iit4_2023_fig1a_substrate()
    with pytest.raises(TypeError, match="sequence of node indices or labels"):
        pyphi.analyze(substrate, (1, 0, 0), subset="AB", compute="sia")


def test_a_candidate_system_in_another_state_is_rejected():
    substrate = examples.iit4_2023_fig1a_substrate()
    with pytest.raises(ValueError, match="not a system of this substrate"):
        substrate.complexes((1, 0, 0), candidates=[System(substrate, (0, 0, 0))])


@pytest.mark.parametrize(
    "candidates",
    [
        [(1, 2), (2, 1)],
        [(1, 2), (0, 1, 2), ("B", "C")],
        [(0, 1), (0, 2), (1, 0), (1, 2), (2, 0), (2, 1)],
    ],
)
def test_candidates_naming_one_system_twice_are_evaluated_once(candidates):
    """Two spellings of one system would tie with each other in the exclusion
    cascade and exclude each other, hiding the true complex."""
    from pyphi.conf import presets

    substrate = examples.basic_substrate()
    state = (1, 0, 0)
    with config.override(**presets.iit4_2023):
        found = substrate.complexes(state, candidates=candidates)
        maximal = substrate.maximal_complex(state, candidates=candidates)
        sias = substrate.all_sias(state, candidates=candidates)
    assert [c.unit_indices for c in found] == [(1, 2)]
    assert found[0].phi == pytest.approx(2.0)
    assert maximal.unit_indices == (1, 2)
    assert len({s.unit_indices for s in sias}) == len(sias)


def test_a_candidate_system_is_checked_under_the_formalism_of_the_call():
    """A System built under IIT 4.0 in a state IIT 3.0 cannot analyze must be
    rejected as the same candidate given as a subset is, not scored 0."""
    from pyphi.conf import presets

    substrate = examples.marshall_2023_fig1_substrate()
    state = (0, 0, 0, 1)
    with pytest.raises(exceptions.StateUnreachableForwardsError):
        substrate.all_sias(state, candidates=[(0, 2)], formalism="IIT_3_0")
    with config.override(**presets.iit4_2026):
        system = System(substrate, state, subset=(0, 2))
    with pytest.raises(exceptions.StateUnreachableForwardsError):
        substrate.all_sias(state, candidates=[system], formalism="IIT_3_0")


def test_a_duplicate_candidate_system_in_another_state_is_rejected():
    """The state check runs before duplicates are skipped."""

    substrate = examples.iit4_2023_fig1a_substrate()
    with pytest.raises(ValueError, match="not a system of this substrate"):
        substrate.all_sias(
            (1, 0, 0),
            candidates=[(0, 1, 2), System(substrate, (0, 0, 0))],
        )


def _little_endian_states(n):
    return [tuple((i >> k) & 1 for k in range(n)) for i in range(2**n)]


def _construction_routes(substrate):
    """The same binary substrate built through every TPM spelling the
    constructor accepts."""
    from pyphi.core.tpm.factored import FactoredTPM

    n = substrate.size
    factors = [np.asarray(substrate.factored_tpm.factor(j)) for j in range(n)]
    space = tuple(tuple(s) for s in substrate.factored_tpm.state_space)
    cm = np.asarray(substrate.cm)
    states = _little_endian_states(n)
    by_node = np.array([[factors[j][s][1] for j in range(n)] for s in states])
    multidimensional = np.zeros((2,) * n + (n,))
    explicit = np.zeros((2,) * n + (n, 2))
    for s in states:
        for j in range(n):
            multidimensional[(*s, j)] = factors[j][s][1]
            explicit[(*s, j)] = factors[j][s]
    return {
        "marginals": Substrate(marginals=factors, state_space=space, cm=cm),
        "state_by_unit": Substrate(by_node, cm=cm),
        "state_by_node_alphabet": Substrate(by_node, alphabet=2, cm=cm),
        "multidimensional": Substrate(multidimensional, cm=cm),
        "explicit_alphabet": Substrate(explicit, cm=cm),
        "marginals_alphabet": Substrate(marginals=factors, alphabet=2, cm=cm),
        "marginals_alphabet_per_unit": Substrate(
            marginals=factors, alphabet=[2] * n, cm=cm
        ),
        "from_factored": Substrate.from_factored(
            FactoredTPM(factors=factors, state_space=space), cm=cm
        ),
    }


@pytest.mark.parametrize(
    ("kwargs", "state"),
    [
        ({"seed": 52, "n": 3}, (0, 0, 1)),
        ({"seed": 120, "n": 3}, (1, 0, 1)),
    ],
)
def test_every_construction_route_gives_the_same_substrate_and_analysis(kwargs, state):
    """Marginals, state-by-unit, multidimensional and explicit-alphabet TPMs
    and a FactoredTPM describing the same dynamics build equal substrates,
    and a state-by-state TPM builds one with the same analysis."""
    from pyphi.conf import presets
    from test.hypothesis_utils import random_substrate

    substrate = random_substrate(**kwargs)
    routes = _construction_routes(substrate)
    n = substrate.size
    states = _little_endian_states(n)
    factors = [np.asarray(substrate.factored_tpm.factor(j)) for j in range(n)]
    by_state = np.array(
        [
            [np.prod([factors[j][s][t[j]] for j in range(n)]) for t in states]
            for s in states
        ]
    )
    for name, built in routes.items():
        assert built == routes["marginals"], name
    with config.override(**presets.iit4_2026):
        expected = pyphi.analyze(routes["marginals"], state, parallel=False)
        for built in [*routes.values(), Substrate(by_state, cm=substrate.cm)]:
            got = pyphi.analyze(built, state, parallel=False)
            assert got.phi == pytest.approx(expected.phi, rel=1e-10, abs=1e-10)
            assert got.big_phi == pytest.approx(expected.big_phi, rel=1e-10, abs=1e-10)
            assert len(got.ces.distinctions) == len(expected.ces.distinctions)
    assert expected.phi > 0 and expected.ces.distinctions


def test_a_kary_explicit_alphabet_tpm_builds_the_marginals_substrate():
    """A padded k-ary TPM with its state space, and marginals with a
    per-unit alphabet, build the substrate the marginals and state space
    build, with the same analysis."""
    from pyphi.conf import presets
    from test.hypothesis_utils import random_substrate

    alphabet = (3, 2, 2)
    substrate = random_substrate(18, 3, alphabet=alphabet)
    factors = [np.asarray(substrate.factored_tpm.factor(j)) for j in range(3)]
    explicit = np.zeros((*alphabet, 3, max(alphabet)))
    for s in np.ndindex(*alphabet):
        for j in range(3):
            explicit[(*s, j)][: alphabet[j]] = factors[j][s]
    space = tuple(tuple(range(k)) for k in alphabet)
    routes = [
        Substrate(explicit, cm=substrate.cm, state_space=space),
        Substrate(marginals=factors, alphabet=list(alphabet), cm=substrate.cm),
    ]
    with config.override(**presets.iit4_2026):
        expected = pyphi.analyze(substrate, (1, 1, 1), parallel=False)
        for built in routes:
            assert built == substrate
            got = pyphi.analyze(built, (1, 1, 1), parallel=False)
            assert got.phi == pytest.approx(expected.phi, rel=1e-10, abs=1e-10)
            assert got.big_phi == pytest.approx(expected.big_phi, rel=1e-10, abs=1e-10)
    assert expected.phi > 0


def test_create_substrate_specs_build_the_numpy_substrate():
    """create_substrate from a list of unit specs or a mapping in any key
    order builds the substrate written out by hand with numpy."""
    from pyphi.substrate_generator import create_substrate

    params = {"floor": 0.1, "ceiling": 0.85}
    specs = [
        {"mechanism": "and", "inputs": (1, 2), "params": params},
        {"mechanism": "or", "inputs": (0, 2), "params": params},
        {"mechanism": "xor", "inputs": (0, 1), "params": params},
    ]
    # A = AND(B, C), B = OR(A, C), C = XOR(A, B), little-endian rows.
    tpm = np.array(
        [
            [
                0.85 if (b and c) else 0.1,
                0.85 if (a or c) else 0.1,
                0.85 if (a ^ b) else 0.1,
            ]
            for a, b, c in _little_endian_states(3)
        ]
    )
    by_hand = Substrate(
        tpm, cm=np.array([[0, 1, 1], [1, 0, 1], [1, 1, 0]]), unit_labels=("A", "B", "C")
    )
    assert create_substrate(specs) == by_hand
    assert create_substrate({2: specs[2], 0: specs[0], 1: specs[1]}) == by_hand


@pytest.mark.parametrize("dtype", [bool, int, float])
def test_binary_cm_preserves_connectivity(dtype):
    sub = Substrate(np.array([[0.5], [0.5]]), cm=np.array([[1]], dtype=dtype))
    assert sub.cm.tolist() == [[1]]


@pytest.mark.parametrize("value", [0.5, -1, 2, float("nan"), "1"])
def test_nonbinary_cm_fails_before_conversion(value):
    with pytest.raises(ValueError, match="binary"):
        Substrate(np.array([[0.5], [0.5]]), cm=[[value]])


@pytest.mark.parametrize(
    "route",
    [
        Substrate,
        Substrate.from_factored,
        lambda tpm, **kw: Substrate(marginals=tpm, **kw),
    ],
)
def test_factored_routes_keep_alphabets_and_independent_display_labels(route):
    original = Substrate(
        np.array([[0.2], [0.8]]), state_space=("off", "on"), unit_labels=("X",)
    )
    inherited = route(original.tpm)
    renamed = route(original.tpm, unit_labels=("Y",))
    assert inherited.state_space == renamed.state_space == (("off", "on"),)
    assert tuple(inherited.unit_labels) == original.tpm.unit_labels == ("X",)
    assert tuple(renamed.unit_labels) == renamed.tpm.unit_labels == ("Y",)
    assert list(renamed.tpm.to_pandas().columns) == ["Y"]
    assert list(original.tpm.to_pandas().columns) == ["X"]


def test_lesion_averages_only_specified_inputs_and_clamp_replaces_output():
    # A binary unit and a ternary unit both depend on both previous states.
    from pyphi.core.tpm import FactoredTPM

    a = np.array([[0.15, 0.2, 0.35], [0.6, 0.8, 0.9]])
    b = np.array(
        [
            [[0.2, 0.3, 0.5], [0.1, 0.5, 0.4], [0.6, 0.2, 0.2]],
            [[0.1, 0.7, 0.2], [0.6, 0.3, 0.1], [0.3, 0.3, 0.4]],
        ]
    )
    sub = Substrate(
        FactoredTPM(
            [np.stack([1 - a, a], axis=-1), b],
            state_space=(("off", "on"), (-1, 0, 1)),
            unit_labels=("A", "B"),
        )
    )
    lesion = sub.lesion([("B", 0)])
    assert lesion == sub.lesion((1,), ("A",))
    assert lesion == sub.lesion(sources=("B",), targets=(0,))
    assert lesion.tpm.parents(0) == (0,)
    np.testing.assert_allclose(
        lesion.tpm.compact_factor(0), sub.tpm.compact_factor(0).mean(axis=1)
    )
    np.testing.assert_array_equal(lesion.tpm.compact_factor(1), b)
    assert lesion.cm.tolist() == [[1, 1], [0, 1]]
    both = sub.lesion(("A", 1), ("B",))
    np.testing.assert_allclose(both.tpm.compact_factor(1), b.mean(axis=(0, 1)))
    np.testing.assert_array_equal(
        both.tpm.compact_factor(1), sub.tpm.marginalize_out((0, 1)).compact_factor(1)
    )
    clamped = lesion.intervene({"B": -1})
    assert clamped.tpm.parents(1) == ()
    assert clamped.cm.tolist() == [[1, 0], [0, 0]]
    for current in pyphi.utils.all_states((2, 3)):
        np.testing.assert_array_equal(clamped.tpm.row(current)[1], [1, 0, 0])
        np.testing.assert_array_equal(
            clamped.tpm.row(current)[0], lesion.tpm.row(current)[0]
        )
    assert sub.cm.tolist() == [[1, 1], [1, 1]]
    np.testing.assert_array_equal(sub.tpm.compact_factor(1), b)
    assert clamped.tpm.unit_labels == sub.tpm.unit_labels
    assert clamped.state_space == sub.state_space
    assert clamped.intervene({1: 1}).tpm.compact_factor(1).tolist() == [0, 0, 1]


def test_intervention_matches_dynamics_with_a_fixed_clamp():
    # A copies B and B copies A. Clamping A to "on" changes B on the next step.
    from pyphi.dynamics import simulate

    sub = Substrate(
        np.array([[0, 0], [0, 1], [1, 0], [1, 1]]), unit_labels="AB", state_space=(1, 2)
    )
    clamp = sub.intervene({"A": 2})
    opts = {"initial_state": (1, 0), "timesteps": 5, "seed": 13}
    assert simulate(clamp.joint_tpm(), **opts) == simulate(
        sub.joint_tpm(), clamp={0: 1}, **opts
    )
    assert clamp.cm.tolist() == [[0, 1], [0, 1]]
    with pytest.raises(ValueError, match="state labels"):
        sub.intervene({0: 0})
    with pytest.raises(ValueError, match="more than once"):
        sub.inactivate({0: 1, "A": 2})
    with pytest.raises(ValueError, match="unknown unit"):
        sub.lesion([("Q", "B")])


def test_substrate_equality_and_hash_ignore_nonessential_parents():
    """Dense and compact factored Substrates with identical dynamics and CM
    compare equal and hash equal."""
    from pyphi.core.tpm.factored import FactoredTPM

    cm = np.array([[0, 1], [1, 0]])
    # Unit 0 copies unit 1; unit 1 copies unit 0 (exact dyadic probabilities
    # so dense ``1 - p`` matches the table bit-for-bit).
    table = np.array([[0.75, 0.25], [0.125, 0.875]])
    compact = Substrate.from_factored(
        FactoredTPM.from_factors([table, table], [(1,), (0,)]), cm=cm
    )
    dense_sbn = np.array(
        [[0.25, 0.25], [0.25, 0.875], [0.875, 0.25], [0.875, 0.875]], dtype=np.float64
    )
    dense = Substrate(dense_sbn, cm=cm)
    assert compact == dense
    assert hash(compact) == hash(dense)
    different = Substrate(
        np.array([[0.25, 0.25], [0.25, 0.5], [0.875, 0.25], [0.875, 0.5]]), cm=cm
    )
    assert compact != different
    assert dense != different


def test_substrate_from_factors_auto_cm_and_large_sparse_operations():
    """Substrate.from_factors derives sparse cm from parents, preserves
    sparsity on FactoredTPM input, and supports 70+ units end-to-end."""
    from pyphi.substrate_generator import build_substrate

    n = 70
    t = np.array([[[0.9, 0.1], [0.5, 0.5]], [[0.5, 0.5], [0.1, 0.9]]])
    parents = [((i - 1) % n, (i + 1) % n) for i in range(n)]
    sub = Substrate.from_factors([t] * n, parents)
    assert sub.size == n
    assert int(sub.cm.sum()) == 2 * n
    assert Substrate(sub.tpm).cm.tolist() == sub.cm.tolist()

    # Fingerprint, serialization, DBN export, generator, and simulation all
    # scale past NumPy's 64-axis full-rank limit.
    restored = pyphi.serialize.loads(pyphi.serialize.dumps(sub))
    assert restored == sub
    assert restored._fingerprint == sub._fingerprint
    dbn = sub.to_dbn_dict()
    assert len(dbn["edges"]) == 2 * n

    generated = build_substrate("ising", sub.cm, temperature=0.5)
    assert generated.size == n
    traj = generated.simulate((0,) * n, timesteps=10, seed=0)
    assert len(traj) == 10 and len(traj[0]) == n
