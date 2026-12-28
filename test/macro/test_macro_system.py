"""Tests for pyphi.macro.system: the MacroSystem protocol implementer."""

import numpy as np
import pytest

from pyphi import Direction
from pyphi import config
from pyphi.conf import presets
from pyphi.core.tpm.factored import FactoredTPM
from pyphi.examples import EXAMPLES
from pyphi.exceptions import TransitionUnreachableError
from pyphi.macro import MacroSystem
from pyphi.macro import macro_tpms
from pyphi.macro.criteria import constituent_system
from pyphi.macro.criteria import unit_integration
from pyphi.macro.units import MacroUnit
from pyphi.macro.units import blackbox
from pyphi.macro.units import coarse_grain
from pyphi.macro.units import micro_unit
from pyphi.models.partitions import DirectedBipartition
from pyphi.substrate import Substrate
from pyphi.system import System
from pyphi.utils import all_states
from test.conftest import IIT_4_CONFIG
from test.macro.test_macro_tpm import CG_TPM
from test.macro.test_macro_tpm import _asymmetric_substrate
from test.macro.test_macro_tpm import _bbx_micro_tpm


def _cg_macro_system():
    substrate = Substrate(CG_TPM, unit_labels=("A", "B", "C", "D"))
    units = (
        MacroUnit((0, 1), 1, coarse_grain(2, on_counts={2})),
        MacroUnit((2, 3), 1, coarse_grain(2, on_counts={2})),
    )
    return MacroSystem.from_micro(substrate, units, ((0, 0, 0, 0),))


class TestConstruction:
    def test_bare_state_wrapped_when_all_grains_one(self):
        substrate = Substrate(CG_TPM)
        units = (
            MacroUnit((0, 1), 1, coarse_grain(2, on_counts={2})),
            MacroUnit((2, 3), 1, coarse_grain(2, on_counts={2})),
        )
        system = MacroSystem.from_micro(substrate, units, (0, 0, 0, 0))
        assert system.micro_history == ((0, 0, 0, 0),)

    def test_bare_state_rejected_with_higher_grain(self):
        substrate = _asymmetric_substrate()
        units = (MacroUnit((0, 1), 2, blackbox(2, 2, (0,))),)
        with pytest.raises(ValueError, match="history"):
            MacroSystem.from_micro(substrate, units, (1, 0, 1, 0))

    @pytest.mark.parametrize("form", ["tuple", "list", "array", "array_rows"])
    def test_construction_uses_trailing_history_window(self, form):
        substrate = Substrate([[0, 0], [0, 1], [1, 0], [1, 1]])
        units = (MacroUnit((0,), 2, (0, 0, 0, 1)),)
        states = ((0, 1), (1, 0), (0, 1))
        history = {
            "tuple": states,
            "list": list(states),
            "array": np.asarray(states),
            "array_rows": [np.asarray(state) for state in states],
        }[form]
        expected = MacroSystem.from_micro(substrate, units, states[-2:])
        assert MacroSystem.from_micro(substrate, units, history) == expected
        assert constituent_system(substrate, units, history) == expected
        cause, effect = macro_tpms(substrate, units, history)
        np.testing.assert_array_equal(cause.factor(0), expected.cause_marginal.factor(0))
        assert Substrate(effect) == expected.substrate

    @pytest.mark.parametrize(
        "construct",
        [MacroSystem.from_micro, macro_tpms, constituent_system, unit_integration],
    )
    def test_zero_probability_history_rejected(self, construct):
        substrate = Substrate([[0, 0], [0, 1], [1, 0], [1, 1]])
        units = (MacroUnit((0,), 2, (0, 0, 0, 1)),)
        with pytest.raises(TransitionUnreachableError, match="zero probability"):
            construct(substrate, units, np.array([[0, 0], [1, 1]]))

    def test_macro_state_from_history(self):
        system = _cg_macro_system()
        assert system.state == (0, 0)

    def test_eq18_overlap_rejected(self):
        substrate = Substrate(CG_TPM)
        units = (
            MacroUnit((0, 1), 1, coarse_grain(2, on_counts={2})),
            MacroUnit((1, 2), 1, coarse_grain(2, on_counts={2})),
        )
        with pytest.raises(ValueError, match="disjoint"):
            MacroSystem.from_micro(substrate, units, (0, 0, 0, 0))

    def test_apportionment_inside_system_rejected(self):
        substrate = _asymmetric_substrate()
        units = (
            MacroUnit(
                (0, 1),
                1,
                coarse_grain(2, on_counts={2}),
                background_apportionment=(2,),
            ),
            MacroUnit((2,), 1, (0, 1)),
        )
        with pytest.raises(ValueError, match=r"disjoint|background"):
            MacroSystem.from_micro(substrate, units, (1, 0, 1, 0))

    def test_a_system_can_be_built_under_iit3_but_has_no_phi(self):
        substrate = _asymmetric_substrate()
        units = (MacroUnit((0, 1), 1, coarse_grain(2, on_counts={2})),)
        expected = MacroSystem.from_micro(substrate, units, (1, 0, 1, 0))
        phi = expected.sia(formalism="IIT_4_0_2026").phi
        message = r"defined only for IIT 4\.0"
        with config.override(**presets.iit3):
            system = MacroSystem.from_micro(substrate, units, (1, 0, 1, 0))
            assert system == expected
            assert system.cause_marginal == expected.cause_marginal
            assert system.effect_marginal == expected.effect_marginal
            for compute in (system.sia, system.ces, system.distinctions):
                with pytest.raises(ValueError, match=message):
                    compute()
            assert system.sia(formalism="IIT_4_0_2026").phi == phi
        with pytest.raises(ValueError, match=message):
            system.sia(formalism="IIT_3_0")

    def test_eq12_nested_apportionment_rejected(self):
        substrate = _asymmetric_substrate()
        inner = MacroUnit((0,), 1, (0, 1), background_apportionment=(3,))
        outer = MacroUnit((inner, 1), 1, coarse_grain(2, on_counts={2}))
        with pytest.raises(ValueError, match=r"Eq\. 13"):
            MacroSystem.from_micro(substrate, (outer,), ((1, 0, 1, 0),))

    def test_nonbinary_substrate_rejected(self):
        # A 1-node ternary substrate, built from a uniform factor
        factor = np.full((3, 3), 1 / 3)
        substrate = Substrate.from_factored(FactoredTPM(factors=[factor]))
        with pytest.raises(ValueError, match="binary"):
            MacroSystem.from_micro(substrate, (micro_unit(0),), ((0,),))

    def test_constituent_outside_substrate_rejected(self):
        substrate = _asymmetric_substrate()
        units = (micro_unit(7),)
        with pytest.raises(ValueError, match="substrate"):
            MacroSystem.from_micro(substrate, units, ((1, 0, 1, 0),))

    def test_direct_construction_directs_to_from_micro(self):
        substrate = _asymmetric_substrate()
        with pytest.raises(TypeError, match="from_micro"):
            MacroSystem(substrate, (0,) * substrate.size)


class TestProtocolSurface:
    def test_tpms_and_shape(self):
        system = _cg_macro_system()
        assert system.size == 2
        assert system.unit_indices == (0, 1)
        assert np.array_equal(system.cm, np.ones((2, 2)))
        for tpm in (system.cause_marginal, system.effect_marginal):
            for k in range(2):
                assert tpm.factor(k).shape == (2, 2, 2)

    def test_both_tpms_have_the_labels_of_the_units(self):
        system = _cg_macro_system()
        given = MacroSystem.from_micro(
            system.micro_substrate,
            system.macro_units,
            system.micro_history,
            unit_labels=["X", "Y"],
        )
        for macro, labels in ((system, ("AB", "CD")), (given, ("X", "Y"))):
            assert macro.cause_marginal.unit_labels == labels
            assert macro.effect_marginal.unit_labels == labels

    def test_proper_tpms_equal_tpms(self):
        system = _cg_macro_system()
        for k in range(2):
            assert np.array_equal(
                system.proper_cause_marginal.factor(k), system.cause_marginal.factor(k)
            )
            assert np.array_equal(
                system.proper_effect_marginal.factor(k), system.effect_marginal.factor(k)
            )

    def test_units_use_macro_tpms(self):
        system = _cg_macro_system()
        assert len(system.units) == 2
        assert len(system.macro_units) == 2

    def test_apply_partition_preserves_type_and_fields(self):
        from pyphi.partition import system_partitions

        system = _cg_macro_system()
        partition = next(
            iter(system_partitions(system.unit_indices, system.unit_labels))
        )
        cut = system.apply_partition(partition)
        assert isinstance(cut, MacroSystem)
        assert cut.units == system.units
        assert cut.micro_history == system.micro_history
        assert cut.is_partitioned

    def test_equality_and_hash(self):
        a = _cg_macro_system()
        b = _cg_macro_system()
        assert a == b
        assert hash(a) == hash(b)
        substrate = Substrate(CG_TPM, unit_labels=("A", "B", "C", "D"))
        c = MacroSystem.from_micro(
            substrate,
            (
                MacroUnit((0, 1), 1, coarse_grain(2, on_counts={1, 2})),
                MacroUnit((2, 3), 1, coarse_grain(2, on_counts={2})),
            ),
            ((0, 0, 0, 0),),
        )
        assert a != c


def _identity_macro(substrate, state, subset, unit_labels):
    units = tuple(micro_unit(i) for i in subset)
    return MacroSystem.from_micro(
        substrate, units, (tuple(state),), unit_labels=unit_labels
    )


def _examples_for_reduction():
    # The macro formalism defines no macro connectivity (cm is all-ones),
    # so micro comparators with explicit sparse cms are rebuilt as
    # all-ones-cm twins via Substrate.from_factored.
    basic = EXAMPLES["substrate"]["basic"]()
    xor = EXAMPLES["substrate"]["xor"]()
    xor_allones = Substrate.from_factored(xor.factored_tpm, unit_labels=["A", "B", "C"])
    grid3 = EXAMPLES["substrate"]["grid3"]()
    grid3_allones = Substrate.from_factored(
        grid3.factored_tpm, unit_labels=["A", "B", "C"]
    )
    return [
        (basic, (1, 0, 0)),
        (xor_allones, (0, 0, 0)),
        (grid3_allones, (0, 0, 0)),
    ]


class TestMicroReduction:
    """Identity macroing == System (paper p. 10). The macro TPMs come out of
    different arithmetic, so φ values agree to config.numerics.precision,
    not bit for bit."""

    @pytest.mark.parametrize(
        "substrate,state",
        _examples_for_reduction(),
        ids=["basic", "xor", "grid3"],
    )
    def test_full_system_sia_matches(self, substrate, state):
        with config.override(**presets.iit4_2023):
            subset = tuple(range(substrate.size))
            labels = [str(label) for label in substrate.unit_labels]
            macro = _identity_macro(substrate, state, subset, labels)
            micro = System(substrate, state)
            macro_sia = macro.sia()
            micro_sia = micro.sia()
            assert macro_sia.phi == micro_sia.phi
            assert macro_sia.partition == micro_sia.partition

    @pytest.mark.parametrize(
        "substrate,state",
        _examples_for_reduction(),
        ids=["basic", "xor", "grid3"],
    )
    def test_full_system_ces_matches(self, substrate, state):
        with config.override(**presets.iit4_2023):
            subset = tuple(range(substrate.size))
            labels = [str(label) for label in substrate.unit_labels]
            macro = _identity_macro(substrate, state, subset, labels)
            micro = System(substrate, state)
            macro_ces = macro.ces()
            micro_ces = micro.ces()
            assert macro_ces.sia.phi == micro_ces.sia.phi
            macro_distinctions = list(macro_ces.distinctions)
            micro_distinctions = list(micro_ces.distinctions)
            assert len(macro_distinctions) == len(micro_distinctions)
            for m_dist, u_dist in zip(
                macro_distinctions, micro_distinctions, strict=True
            ):
                assert m_dist.mechanism == u_dist.mechanism
                assert m_dist.phi == pytest.approx(u_dist.phi, abs=1e-13)

    def test_subset_system_sia_matches(self):
        """Background path: identity macroing of a proper subset."""
        with config.override(**presets.iit4_2023):
            substrate = EXAMPLES["substrate"]["basic"]()
            state = (1, 0, 0)
            subset = (0, 1)
            macro = _identity_macro(substrate, state, subset, ["A", "B"])
            micro = System(substrate, state, subset=subset)
            assert macro.sia().phi == micro.sia().phi


class TestPaperExample1:
    """Marshall et al. 2026, Example 2 (coarse-graining, Fig. 5).

    Example 1 in the bioRxiv preprint.
    """

    def test_micro_panel(self):
        with config.override(**presets.iit4_2023):
            substrate = Substrate(CG_TPM, unit_labels=("A", "B", "C", "D"))
            state = (0, 0, 0, 0)
            panel = {
                (0,): 0.003976279885291341,
                (0, 1): 0.044088890564147803,
                (0, 1, 2, 3): 0.02015654077792439,
            }
            for nodes, expected in panel.items():
                phi = System(substrate, state, subset=nodes).sia().phi
                assert phi == pytest.approx(expected, abs=1e-13)

    def test_macro_phi_s(self):
        """phi_s of the exact construction TPM.

        The authors' committed value (1.0039763812908649) was computed
        from their hand-entered macro TPM, which contains a rounding
        (0.006833 for 0.0615/9) and a hand-entry error (0.9212 for
        0.9216 = 0.96**2); see
        test_macro_tpm.TestPaperExampleTPMs.test_cg_construction_exact.
        The value below is the 2.0 pipeline's result for the exact
        construction TPM, recorded as this project's golden.
        """
        with config.override(**presets.iit4_2023):
            system = _cg_macro_system()
            assert system.sia().phi == pytest.approx(1.0040208141253277, abs=1e-13)

    def test_authors_committed_tpm_reproduces_their_phi_s(self):
        """Config-mapping cross-check against the authors' literal TPM."""
        with config.override(**presets.iit4_2023):
            authors_tpm = np.array(
                [
                    [0.006833, 0.006833],
                    [0.0256, 0.7855],
                    [0.7855, 0.0256],
                    [0.9212, 0.9212],
                ]
            )
            substrate = Substrate(authors_tpm, unit_labels=("a", "b"))
            phi = System(substrate, (0, 0)).sia().phi
            assert phi == pytest.approx(1.0039763812908649, abs=1e-15)

    def test_macro_beats_micro(self):
        with config.override(**presets.iit4_2023):
            system = _cg_macro_system()
            assert system.sia().phi > 0.044088890564147803


class TestPaperExample2:
    """Marshall et al. 2026, Example 3 (black-boxing, Fig. 6).

    Example 2 in the bioRxiv preprint.
    """

    def _macro_system(self):
        substrate = Substrate(_bbx_micro_tpm(), unit_labels=tuple("ABCDEFGH"))
        units = (
            MacroUnit((0, 1, 2, 3), 2, blackbox(4, 2, (2,))),
            MacroUnit((4, 5, 6, 7), 2, blackbox(4, 2, (2,))),
        )
        ones = (1,) * 8
        return MacroSystem.from_micro(substrate, units, (ones, ones))

    def test_macro_phi_s(self):
        """The strong anchor: the authors computed this TPM (rather than
        entering it by hand), the construction matches it to 1e-16, and
        the committed phi_s reproduces bit-for-bit under the mapped
        config."""
        with config.override(**presets.iit4_2023):
            assert self._macro_system().sia().phi == pytest.approx(
                1.1183776016500528, abs=1e-13
            )

    def test_micro_panel(self):
        with config.override(**presets.iit4_2023):
            substrate = Substrate(_bbx_micro_tpm(), unit_labels=tuple("ABCDEFGH"))
            ones = (1,) * 8
            panel = {
                (0, 2, 4, 6): 0.135185781056239,
                (0, 1, 2, 3): 0.02998866492258486,
            }
            for nodes, expected in panel.items():
                phi = System(substrate, ones, subset=nodes).sia().phi
                assert phi == pytest.approx(expected, abs=1e-13)

    def test_macro_beats_micro(self):
        with config.override(**presets.iit4_2023):
            assert self._macro_system().sia().phi > 0.135185781056239


def test_macro_fingerprint_distinguishes_macro_from_plain_and_is_deterministic():
    """The fingerprint of a macro system covers its TPM for causes.

    System._fingerprint covers only the substrate, which a macro system and an
    ordinary System can share although their cause repertoires differ.
    """
    m = _cg_macro_system()
    plain = System(m.substrate, m.state)
    assert m._fingerprint != plain._fingerprint
    # Re-constructing the identical macro system reproduces the fingerprint.
    assert m._fingerprint == _cg_macro_system()._fingerprint


HISTORY_SPELLINGS = [
    np.array,
    lambda history: tuple(np.array(state) for state in history),
    lambda history: [list(state) for state in history],
]


@pytest.mark.parametrize("spell", HISTORY_SPELLINGS)
def test_macro_construction_accepts_numpy_histories(spell):
    """The constructors take the history forms the grain search takes."""
    from pyphi.macro.tpm import macro_tpms

    substrate = _asymmetric_substrate()
    grain1 = (
        MacroUnit((0, 1), 1, coarse_grain(2, on_counts={2})),
        MacroUnit((2,), 1, (0, 1)),
    )
    grain2 = (MacroUnit((0, 1), 2, blackbox(2, 2, (1,))), MacroUnit((2,), 1, (0, 1)))
    with config.override(**presets.iit4_2026):
        for units, history in [
            (grain1, ((1, 0, 1, 0),)),
            (grain2, ((0, 1, 1, 0), (1, 0, 1, 0))),
        ]:
            expected = macro_tpms(substrate, units, history)
            got = macro_tpms(substrate, units, spell(history))
            for e, g in zip(expected, got, strict=True):
                np.testing.assert_array_equal(np.asarray(g), np.asarray(e))
        ref = MacroSystem.from_micro(substrate, grain1, ((1, 0, 1, 0),))
        assert (
            MacroSystem.from_micro(substrate, grain1, spell(((1, 0, 1, 0),))).sia().phi
            == ref.sia().phi
        )


def test_identity_macro_of_a_disconnected_system_is_reducible_like_the_micro():
    """A system that is not strongly connected has a null analysis, whether
    built from micro units or from identity macro units."""
    from pyphi.formalism.iit4 import NullSystemIrreducibilityAnalysis
    from test.example_substrates import dual_and_xor_substrate

    substrate, state = dual_and_xor_substrate(), (0, 0, 0, 0)
    with config.override(**presets.iit4_2026):
        micro = System(substrate, state).sia()
        macro = MacroSystem.from_micro(
            substrate, [micro_unit(i) for i in range(4)], (state,)
        ).sia()
    assert isinstance(micro, NullSystemIrreducibilityAnalysis)
    assert isinstance(macro, NullSystemIrreducibilityAnalysis)
    assert np.array_equal(
        MacroSystem.from_micro(
            substrate, [micro_unit(i) for i in range(4)], (state,)
        ).substrate.cm,
        substrate.cm,
    )


@pytest.mark.parametrize(
    ("kwargs", "inactivated", "state", "units"),
    [
        ({"seed": 52, "n": 3}, None, (0, 0, 1), (0, 1, 2)),
        ({"seed": 120, "n": 3}, None, (1, 0, 1), (2, 0, 1)),
        ({"seed": 81, "n": 4, "extreme": 0.3}, None, (1, 0, 1, 0), (0, 1, 2)),
        ({"seed": 81, "n": 4, "extreme": 0.3}, {3: 0}, (1, 0, 1, 0), (0, 1, 2)),
        ({"seed": 13, "n": 4, "extreme": 0.3}, None, (1, 0, 0, 0), (1, 3)),
    ],
    ids=["whole", "out-of-order", "background", "inactivated", "non-contiguous"],
)
def test_identity_macro_system_equals_the_micro_system_under_2026(
    kwargs, inactivated, state, units
):
    """Under 2026, a MacroSystem of single micro units (macro unit i is micro
    unit units[i]) has the micro System's φ_s, MIP, system state,
    distinctions with their purviews and specified states, relations and Φ."""
    from test.hypothesis_utils import random_substrate
    from test.integration.test_metamorphic import assert_nontrivial
    from test.integration.test_metamorphic import assert_same_analysis
    from test.integration.test_metamorphic import ces_form
    from test.integration.test_metamorphic import sia_form

    substrate = random_substrate(**kwargs)
    if inactivated:
        substrate = substrate.inactivate(inactivated)
    with config.override(**presets.iit4_2026):
        micro = System(substrate, state, subset=tuple(sorted(units))).ces()
        macro = MacroSystem.from_micro(
            substrate, [micro_unit(i) for i in units], (state,)
        ).ces()
    identity = tuple(range(substrate.size))
    expected = {"sia": sia_form(micro.sia, identity), "ces": ces_form(micro, identity)}
    got = {"sia": sia_form(macro.sia, units), "ces": ces_form(macro, units)}
    assert_nontrivial(expected)
    assert expected["ces"]["relations"]
    assert_same_analysis(expected, got)


def test_macro_system_apply_partition_preserves_macro_fields_and_hash():
    tpm = np.array([[0.1, 0.2], [0.3, 0.85], [0.85, 0.55], [0.65, 0.7]])
    sub = Substrate(tpm, unit_labels=("A", "B"))
    unit = MacroUnit((0, 1), 1, coarse_grain(2, on_counts={2}))
    with IIT_4_CONFIG:
        ms = MacroSystem.from_micro(sub, (unit,), ((0, 0),))
        h1 = hash(ms)
        assert hash(ms) == h1
        part = DirectedBipartition(Direction.EFFECT, (0,), (0,))
        cut_ms = ms.apply_partition(part)
        assert type(cut_ms) is MacroSystem
        assert cut_ms.macro_units == ms.macro_units
        assert cut_ms.micro_substrate == ms.micro_substrate
        assert cut_ms.micro_history == ms.micro_history
        assert cut_ms.cause_marginal is ms.cause_marginal
        assert cut_ms != ms
        assert hash(cut_ms) != h1


@pytest.mark.parametrize(
    ("preset", "phi"),
    [(presets.iit4_2023, 0.0840385604), (presets.iit4_2026, 0.0582926913)],
)
def test_tied_partitions_count_the_same_for_micro_and_macro_units(preset, phi):
    """Two units in the middle of a chain have minimum partitions with different φ.

    φ is 0.042 if one of their two connections is cut, and 0.084 if both are, so it is
    the same per connection. The higher φ counts. In the 2026 version, the intrinsic
    information of the state limits it. The probabilities of the two systems are
    computed in different ways, and can differ in their last bits.
    """
    end, middle = (0.1, 0.7), (0.3, 0.98, 0.9)
    tpm = [
        [end[b], middle[a + c], middle[b + d], end[c]] for a, b, c, d in all_states(4)
    ]
    substrate, state = Substrate(tpm), (0, 1, 1, 0)
    with config.override(**preset):
        micro = System(substrate, state, subset=(1, 2)).sia()
        macro = MacroSystem.from_micro(
            substrate, [micro_unit(1), micro_unit(2)], state
        ).sia()
    assert micro.phi == pytest.approx(phi, abs=1e-10)
    assert macro.phi == pytest.approx(micro.phi, abs=1e-13)
