import numpy as np
import pytest

from pyphi import examples
from pyphi.actual import Transition
from pyphi.substrate import Substrate
from pyphi.system import System


def _example_items(kind):
    return sorted(examples.EXAMPLES[kind].items())


def test_examples_registry_contains_expected_categories():
    expected = {"substrate", "system", "tpm", "transition"}
    assert expected.issubset(examples.EXAMPLES.keys())


def test_register_example_rejects_unknown_category():
    """A function whose name does not end in a known category raises, rather
    than registering under a spurious one.
    """
    with pytest.raises(ValueError, match="must end in one of"):

        @examples.register_example
        def something_bogus():  # 'bogus' is not a known category
            return None


@pytest.mark.parametrize("name, func", _example_items("substrate"))
def test_example_substrates_construct(name, func):
    substrate = func()
    assert isinstance(substrate, Substrate)


@pytest.mark.parametrize("name, func", _example_items("system"))
def test_example_systems_construct(name, func):
    system = func()
    assert isinstance(system, System)


@pytest.mark.parametrize("name, func", _example_items("tpm"))
def test_example_tpms_construct(name, func):
    tpm = func()
    assert isinstance(tpm, np.ndarray)
    assert tpm.ndim == 2
    assert tpm.shape[0] == tpm.shape[1]


@pytest.mark.parametrize("name, func", _example_items("transition"))
def test_example_transitions_construct(name, func):
    transition = func()
    assert isinstance(transition, Transition)


def test_frog_species_build_under_default_config():
    """Each frog species builds a substrate and transition of the expected
    size, with no special configuration required to construct them.
    """
    sizes = {"F1": 8, "F2": 7, "F3": 8}
    for species, size in sizes.items():
        substrate = examples.frog_substrate(species)
        assert isinstance(substrate, Substrate)
        assert substrate.size == size
        assert isinstance(examples.frog_transition(species), Transition)

    with pytest.raises(ValueError, match="unknown frog species"):
        examples.frog_substrate("bogus")


def test_frog_accounts_have_composite_causes():
    """The frogs' actual-causation accounts contain composite (multi-unit)
    causes — most in F3 (which has the composite super-bug detector CC) and
    fewest in the reduced F1 — reproducing the point of Grasso et al. (2021).
    """
    from dataclasses import replace

    from pyphi import actual
    from pyphi import config

    composite_counts = {}
    with config.override(
        actual_causation=replace(
            config.formalism.actual_causation,
            mechanism_partition_scheme="WEDGE_TRIPARTITION",
            alpha_measure="WPMI",
        ),
        validate_system_states=False,
        progress_bars=False,
    ):
        settings = config.formalism.actual_causation
        assert settings.mechanism_partition_scheme == "WEDGE_TRIPARTITION"
        assert settings.alpha_measure == "WPMI"
        for species in ("F1", "F2", "F3"):
            account = actual.account(examples.frog_transition(species))
            composite_counts[species] = sum(
                1 for link in account if len(link.purview) >= 2
            )

    assert composite_counts == {"F1": 2, "F2": 6, "F3": 13}


def test_propagation_delay_d_gate_is_xor():
    """Unit D copies XOR(B, F) from the previous state, for every state."""
    import itertools

    substrate = examples.propagation_delay_substrate()
    tpm = substrate.tpm.to_array()
    for previous in itertools.product((0, 1), repeat=9):
        expected = (previous[1] == 1) ^ (previous[5] == 1)
        assert tpm[previous][3][1] == expected, previous


def test_basic_substrate_honors_passed_cm():
    full = np.ones((3, 3), dtype=int)
    substrate = examples.basic_substrate(cm=full)
    assert np.array_equal(substrate.cm, full)
    # The default connectivity is unchanged.
    default = examples.basic_substrate()
    assert np.array_equal(default.cm, np.array([[0, 0, 1], [1, 0, 1], [1, 1, 0]]))
    # An inconsistent matrix is rejected rather than silently replaced.
    cycle = np.array([[0, 1, 0], [0, 0, 1], [1, 0, 0]])
    with pytest.raises(ValueError, match="under-specified"):
        examples.basic_substrate(cm=cycle)


def test_fig5b_gates_match_the_2014_paper():
    """Figure 5B of the 2014 paper: A = NULL, B = AND(A, C), C = OR(A, B)."""
    substrate = examples.iit3_2014_fig5b_substrate()
    for idx in range(8):
        state = (idx & 1, (idx >> 1) & 1, (idx >> 2) & 1)
        a, b, c = state
        assert substrate.factored_tpm.factor(0)[(*state, 1)] == 1.0  # NULL: always ON
        assert substrate.factored_tpm.factor(1)[(*state, 1)] == float(a and c)
        assert substrate.factored_tpm.factor(2)[(*state, 1)] == float(a or b)


def test_differentiation_macro_tpm_epsilon_zero_limit():
    """At epsilon = 0 the three micro states in macro state 0 have identical
    dynamics, so the coarse-grained probability must equal p^2 exactly."""
    p = 0.9
    macro = examples.differentiation_macro_tpm(p, 0.0)
    assert macro[0][0] == pytest.approx(p * p)
    assert macro[1][0] == pytest.approx((1 - p) * (1 - p))
    # General form: p^2 + (2/3) p epsilon.
    eps = 0.01
    macro = examples.differentiation_macro_tpm(p, eps)
    assert macro[0][0] == pytest.approx(p * p + 2 * p * eps / 3)


# --- marshall_2023_fig3_substrate: which unit supplies the moderate input ---


def _p_on_given_one_unit_on(substrate, unit, source):
    """Probability that ``unit`` turns on when ``source`` alone is on."""
    state = tuple(int(index == source) for index in range(substrate.size))
    return float(substrate.factored_tpm.factor(unit)[state][1])


def test_marshall_2023_fig3_default_is_the_forward_variant():
    default = examples.marshall_2023_fig3_substrate()
    assert default == examples.marshall_2023_fig3_substrate("forward")
    assert default == examples.marshall_2023_fig3_substrate(moderate="forward")
    assert default != examples.marshall_2023_fig3_substrate("back")


@pytest.mark.parametrize(
    ("moderate", "offset"), [("forward", 1), ("back", -2)], ids=["forward", "back"]
)
def test_marshall_2023_fig3_moderate_input_comes_from_the_named_unit(moderate, offset):
    """Among a cluster unit's inputs from the cluster, the strong one (0.45)
    is the previous unit in the loop, the moderate one (0.225) is the unit
    ``moderate`` names, and the other two are weak (0.1)."""
    substrate = examples.marshall_2023_fig3_substrate(moderate)
    for unit in range(5):
        others = [source for source in range(5) if source != unit]
        by_strength = sorted(
            others,
            key=lambda source: _p_on_given_one_unit_on(substrate, unit, source),
        )
        weak, moderate_source, strong = by_strength[:2], by_strength[2], by_strength[3]
        assert strong == (unit - 1) % 5
        assert moderate_source == (unit + offset) % 5
        assert _p_on_given_one_unit_on(substrate, unit, weak[0]) == pytest.approx(
            _p_on_given_one_unit_on(substrate, unit, weak[1])
        )
        assert _p_on_given_one_unit_on(
            substrate, unit, moderate_source
        ) > _p_on_given_one_unit_on(substrate, unit, weak[1])


@pytest.mark.parametrize("moderate", ["next", "forwards", "Forward", "", None, 1])
def test_marshall_2023_fig3_rejects_an_unknown_variant(moderate):
    """Any other value used to select the ``"back"`` variant without a word,
    including ``"next"``, which the documentation named as the default."""
    with pytest.raises(ValueError, match="moderate must be 'forward' or 'back'"):
        examples.marshall_2023_fig3_substrate(moderate)


def test_marshall_2023_fig3_documents_its_own_default():
    import inspect

    signature = inspect.signature(examples.marshall_2023_fig3_substrate)
    assert signature.parameters["moderate"].default == "forward"
    doc = examples.marshall_2023_fig3_substrate.__doc__
    assert '"next"' not in doc
    assert '``"forward"`` (the default)' in doc


@pytest.mark.parametrize(
    ("moderate", "expected"),
    [("forward", 0.12), ("back", 0.10)],
    ids=["forward", "back"],
)
def test_marshall_2023_fig3_cluster_phi_of_each_variant(moderate, expected):
    """φₛ of the cluster {A, B, C, D, E}, to the two decimals the paper
    prints (Marshall et al. 2023, Fig 3C gives 0.12), under the paper's
    formalism: IIT 4.0 (2023) with the background conditioned on its current
    state (Section 2.1)."""
    from dataclasses import replace

    from pyphi import config
    from pyphi.conf import presets

    with config.override(
        **{key: value for key, value in presets.iit4_2023.items() if key != "iit"},
        iit=replace(
            presets.iit4_2023["iit"], background_conditioning="CONDITION_CURRENT_STATE"
        ),
        validate_system_states=False,
        progress_bars=False,
    ):
        substrate = examples.marshall_2023_fig3_substrate(moderate)
        cluster = System(substrate, (0,) * 8, subset=(0, 1, 2, 3, 4))
        assert round(float(cluster.sia().phi), 2) == expected


def test_examples_catalog_info_and_legacy_name_resolution():
    cat = examples.catalog("substrate")
    assert set(cat) == set(examples.EXAMPLES["substrate"])
    basic = examples.example_info("basic")
    assert isinstance(basic, examples.ExampleInfo)
    assert basic.name == "basic"
    assert basic.category == "substrate"
    assert basic.factory is examples.basic_substrate
    assert basic.has_system is True
    assert basic.has_transition is False
    assert basic.description and "\n" not in basic.description

    frog = examples.example_info("frog")
    assert frog.has_system is False
    assert frog.has_transition is True

    assert examples.resolve_example_name("basic") == "basic"
    assert examples.resolve_example_name("basic_network") == "basic"
    assert examples.resolve_example_name("fig4") == "iit3_2014_fig4"
    assert examples.resolve_example_name("frog_example") == "frog"
    assert examples.resolve_example_name("xor_subsystem") == "xor"
    assert examples.resolve_example_name("unknown_xyz") is None

    with pytest.raises(KeyError, match="Known as 'iit3_2014_fig4'"):
        examples.example_info("fig4")
    with pytest.raises(KeyError, match="Did you mean 'xor'"):
        examples.example_info("xorr")
    with pytest.raises(ValueError, match="category must be one of"):
        examples.catalog("bogus")


def test_ac_2019_three_candidate_election_compact_factors():
    sub = examples.ac_2019_three_candidate_election_substrate()
    assert sub.size == 8
    assert np.array_equal(np.asarray(sub.cm), np.ones((8, 8), dtype=int))
    for i in range(7):
        assert sub.factored_tpm.parents(i) == (i,)
        np.testing.assert_array_equal(sub.factored_tpm.compact_factor(i), np.eye(3))
    assert sub.factored_tpm.parents(7) == tuple(range(7))
    # 5 votes for candidate 0, 2 for candidate 1 -> W = 1; 3-3-1 tie -> W = 0.
    assert sub.factored_tpm.row((0, 0, 0, 0, 0, 1, 1, 0))[7, 1] == 1.0
    assert sub.factored_tpm.row((0, 0, 0, 1, 1, 1, 2, 0))[7, 0] == 1.0
