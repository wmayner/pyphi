import numpy as np
import pytest

import pyphi
from pyphi import Direction
from pyphi import System
from pyphi import config
from pyphi import examples
from pyphi import exceptions
from pyphi.conf import presets
from pyphi.substrate import Substrate
from pyphi.substrate import reachable_systems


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
    # 8 rows with 2 columns is not a state-by-unit TPM (2 binary units need
    # 2**2 = 4 rows); the reshape heuristic previously re-associated it into
    # a scrambled 2-unit substrate.
    rng = np.random.default_rng(0)
    bad = rng.random((8, 2))
    bad = bad / bad.sum(axis=1, keepdims=True)
    with pytest.raises(ValueError, match=r"2\*\*2 = 4 rows"):
        Substrate(bad)


@pytest.mark.parametrize(
    ("tpm", "cm", "message"),
    [
        (np.zeros((3, 8)), None, "Give its transpose"),
        (np.zeros((8, 3)), np.ones((2, 2)), r"\(2, 2\), .* 3 units, .* \(3, 3\)"),
        (np.zeros((8, 3)), np.ones((3, 2)), r"square; got shape \(3, 2\)"),
        ("tpm.csv", None, "not an array of probabilities: .*'tpm.csv'"),
        ([[0, 1], [0], [1, 1], [1, 0]], None, "not an array of probabilities"),
    ],
)
def test_an_error_says_what_is_wrong_with_the_arrays(tpm, cm, message):
    with pytest.raises(ValueError, match=message):
        Substrate(tpm, cm=cm)


def test_substrate_2d_tpm_shape_controls():
    # Valid 4x2 binary state-by-unit is accepted with the correct size.
    good = np.array([[0.0, 0.0], [1.0, 0.0], [0.0, 1.0], [1.0, 1.0]])
    assert Substrate(good).size == 2
    # A 2-D array for a non-binary alphabet still raises.
    with pytest.raises(ValueError):
        Substrate(np.zeros((9, 2)), alphabet=3)


@pytest.mark.parametrize("cm", [None, [[0, 1], [1, 0]], np.ones((2, 2), dtype=bool)])
def test_the_connectivity_matrix_shows_what_the_probabilities_depend_on(cm):
    """An additional connection in ``cm`` has no effect."""
    copies = [[0.1, 0.1], [0.1, 0.9], [0.9, 0.1], [0.9, 0.9]]
    substrate = Substrate(copies, cm=cm)
    assert substrate.cm.tolist() == [[0, 1], [1, 0]]
    assert [substrate.tpm.parents(unit) for unit in (0, 1)] == [(1,), (0,)]
    assert substrate == Substrate(copies)
    with config.override(repr_verbosity=0):
        assert repr(substrate) == "Substrate(u0,u1, edges=2)"
    with pytest.raises(ValueError, match="read-only"):
        substrate.cm[0, 0] = 1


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


def test_a_substrate_is_one_line_when_results_are_printed_briefly():
    with config.override(repr_verbosity=0):
        assert repr(examples.basic_substrate()) == "Substrate(ABC, edges=5)"


def test_str(standard):
    print(str(standard))


def test_len(standard):
    assert len(standard) == 3


def test_size(standard):
    assert standard.size == 3


def test_overlapping_iit3_systems_with_the_same_phi_are_not_complexes():
    """In the basic network, (1, 2) and (0, 2) both have Φ = 1 and share unit 2.

    Neither is a complex, so they exclude nothing. The whole network, with the
    lower Φ = 0.1875, is the only complex.
    """
    from pyphi import examples

    substrate = examples.basic_substrate()
    state = (0, 0, 1)
    with config.override(**presets.iit3):
        result = substrate.complexes(state)
    assert len(result) == 1
    assert tuple(result[0].unit_indices) == (0, 1, 2)
    assert abs(float(result[0].phi) - 0.1875) < 1e-4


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
    @pytest.mark.parametrize("seed", range(4))
    @pytest.mark.parametrize("state", [0, 1])
    def test_the_others_are_as_without_the_unit(self, seed, state):
        """Nothing about the inactivated unit C can matter for A and B, not even what
        its probabilities were or which units it was connected with."""
        on = np.random.default_rng(seed).uniform(0.1, 0.9, (2, 2, 2, 3))
        alone = Substrate(on[:, :, state, :2])
        inactivated = Substrate(on, unit_labels="ABC").inactivate({"C": state})
        with config.override(**presets.iit4_2023):
            for now in np.ndindex(2, 2):
                for units in [(0,), (1,), (0, 1)]:
                    expected = System(alone, now, subset=units)
                    actual = System(inactivated, (*now, state), subset=units)
                    np.testing.assert_allclose(
                        actual.cause_repertoire(units, units).squeeze(),
                        expected.cause_repertoire(units, units).squeeze(),
                        rtol=1e-12,
                    )
                    assert actual.sia().phi == pytest.approx(expected.sia().phi)

    def test_the_unit_has_no_connections_and_keeps_its_state(self):
        substrate = examples.iit4_2023_fig7_substrate()
        inactivated = substrate.inactivate({"E": 0})
        assert inactivated == substrate.inactivate({4: 0})
        assert tuple(inactivated.unit_labels) == tuple(substrate.unit_labels)
        cm = inactivated.tpm.infer_cm()
        assert not cm[4].any() and not cm[:, 4].any()
        assert inactivated.tpm.factor(4).squeeze().tolist() == [1, 0]
        with (
            config.override(**presets.iit4_2023),
            pytest.raises(exceptions.StateUnreachableError),
        ):
            System(inactivated, (0, 0, 0, 0, 1))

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
    with pytest.raises(TypeError, match="list or tuple of unit indices or labels"):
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

    substrate = examples.marshall_2023_fig1_substrate()
    state = (0, 0, 0, 1)
    with pytest.raises(exceptions.StateUnreachableForwardsError):
        substrate.all_sias(state, candidates=[(0, 2)], formalism="IIT_3_0")
    with config.override(**presets.iit4_2026):
        system = System(substrate, state, subset=(0, 2))
    with pytest.raises(exceptions.StateUnreachableForwardsError):
        substrate.all_sias(state, candidates=[system], formalism="IIT_3_0")


@pytest.mark.parametrize(
    "search", ["all_sias", "irreducible_sias", "complexes", "maximal_complex"]
)
def test_a_state_that_cannot_occur_is_an_error(search):
    """An empty result would mean that no system of the substrate is irreducible."""
    always_off = Substrate([[0.0], [0.0]])
    with pytest.raises(exceptions.StateUnreachableForwardsError):
        getattr(always_off, search)((1,))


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


def _tables(substrate):
    """Each unit's probabilities, with an axis for the state of every unit."""
    sizes = substrate.tpm.alphabet_sizes
    factors = substrate.tpm.factors
    return [np.broadcast_to(f, (*sizes, f.shape[-1])) for f in factors]


def _construction_routes(substrate):
    """The same binary substrate built through every TPM spelling the
    constructor accepts."""
    from pyphi.core.tpm.factored import FactoredTPM

    n = substrate.size
    factors = _tables(substrate)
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
    from test.hypothesis_utils import random_substrate

    substrate = random_substrate(**kwargs)
    routes = _construction_routes(substrate)
    n = substrate.size
    states = _little_endian_states(n)
    factors = _tables(substrate)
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
    from test.hypothesis_utils import random_substrate

    alphabet = (3, 2, 2)
    substrate = random_substrate(18, 3, alphabet=alphabet)
    factors = _tables(substrate)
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


@pytest.mark.parametrize("sizes", [(2, 2, 2, 2), (3, 3, 3), (3, 2, 3, 2)])
def test_inputs_without_an_effect_leave_every_digit_as_it_is(sizes):
    """Tables over all units give the same numbers as tables over the inputs only.

    Averaging over an input that makes no difference, or adding up its states in another
    order, can change the last digit. Such inputs are therefore left out from the start.
    """
    from pyphi.core.tpm.factored import FactoredTPM

    rng = np.random.default_rng(1)
    n = len(sizes)
    parents = [tuple(sorted({(i - 1) % n, i})) for i in range(n)]
    tables = [
        rng.dirichlet(np.ones(k), size=[sizes[p] for p in own])
        for k, own in zip(sizes, parents, strict=True)
    ]
    over_inputs = FactoredTPM.from_factors(tables, parents)
    over_all = FactoredTPM(
        [
            np.broadcast_to(over_inputs.factor(i), (*sizes, k))
            for i, k in enumerate(sizes)
        ]
    )
    assert over_all.parents(0) == tuple(range(n))
    units = tuple(range(n - 1))
    with config.override(**presets.iit4_2026):
        few, many = (
            pyphi.System(Substrate(tpm), (0,) * n, subset=units)
            for tpm in (over_inputs, over_all)
        )
        assert few.sia().phi == many.sia().phi
        for direction in Direction.both():
            for purview in (units, units[:1]):
                np.testing.assert_array_equal(
                    few.repertoire(direction, units, purview),
                    many.repertoire(direction, units, purview),
                )
                assert (
                    few.find_mip(direction, units, purview).phi
                    == many.find_mip(direction, units, purview).phi
                )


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
def test_a_connectivity_matrix_of_zeros_and_ones_can_have_any_type(dtype):
    sub = Substrate(np.array([[0.5], [0.6]]), cm=np.array([[1]], dtype=dtype))
    assert sub.cm.tolist() == [[1]]


@pytest.mark.parametrize("value", [0.5, -1, 2, float("nan"), "1"])
def test_nonbinary_cm_fails_before_conversion(value):
    with pytest.raises(ValueError, match="only 0 and 1"):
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
            state_space=(("off", "on"), ("low", "mid", "high")),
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
    clamped = lesion.intervene({"B": "low"})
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
    for high in ("high", 2):
        assert clamped.intervene({1: high}).tpm.compact_factor(1).tolist() == [0, 0, 1]


def test_intervention_matches_dynamics_with_a_fixed_clamp():
    # A copies B and B copies A. Clamping A to "on" changes B on the next step.
    from pyphi.dynamics import simulate

    sub = Substrate(
        np.array([[0, 0], [0, 1], [1, 0], [1, 1]]),
        unit_labels="AB",
        state_space=("off", "on"),
    )
    clamp = sub.intervene({"A": "on"})
    opts = {"initial_state": (1, 0), "timesteps": 5, "seed": 13}
    assert simulate(clamp.joint_tpm(), **opts) == simulate(
        sub.joint_tpm(), clamp={0: 1}, **opts
    )
    assert clamp.cm.tolist() == [[0, 1], [0, 0]]
    with pytest.raises(ValueError, match="unit 0 has no state 2"):
        sub.intervene({0: 2})
    with pytest.raises(ValueError, match="more than once"):
        sub.inactivate({0: 1, "A": "on"})
    with pytest.raises(ValueError, match="unknown unit"):
        sub.lesion([("Q", "B")])


def test_substrate_equality_and_hash_ignore_nonessential_parents():
    """A table can have axes for units that make no difference."""
    from pyphi.core.tpm.factored import FactoredTPM

    # Unit 0 copies unit 1; unit 1 copies unit 0 (exact dyadic probabilities
    # so dense ``1 - p`` matches the table bit-for-bit).
    table = np.array([[0.75, 0.25], [0.125, 0.875]])
    compact = Substrate(FactoredTPM.from_factors([table, table], [(1,), (0,)]))
    dense_sbn = np.array(
        [[0.25, 0.25], [0.25, 0.875], [0.875, 0.25], [0.875, 0.875]], dtype=np.float64
    )
    dense = Substrate(dense_sbn)
    assert compact == dense
    assert hash(compact) == hash(dense)
    different = Substrate(
        np.array([[0.25, 0.25], [0.25, 0.5], [0.875, 0.25], [0.875, 0.5]])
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


def test_reachable_systems_takes_state_then_subset():
    substrate = examples.basic_substrate()
    systems = list(reachable_systems(substrate, (1, 0, 0), subset=(0, 1)))
    assert {s.unit_indices for s in systems} <= {(0, 1), (0,), (1,)}
    assert all(s.state == (1, 0, 0) for s in systems)
    with pytest.raises(TypeError):
        list(reachable_systems(substrate, (0, 1), (1, 0, 0)))
