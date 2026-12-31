"""Tests for pyphi.models.explanation (result.explain())."""

import numpy as np
import pytest

import pyphi
from pyphi import examples
from pyphi.direction import Direction
from pyphi.models.explanation import NullResultReason
from pyphi.models.explanation import binding_direction_finding
from pyphi.models.explanation import requirement_binding_finding
from test.conftest import IIT_4_CONFIG


@pytest.fixture(autouse=True)
def _pin_iit4_2023():
    """Pin the 2023/GID formalism for this module, so φ assertions do not
    depend on the ambient default. Tests that need another formalism override
    it locally with a ``with`` block, which nests inside this pin."""
    with IIT_4_CONFIG:
        yield


def test_every_reason_has_a_structural_level():
    for reason in NullResultReason:
        assert reason.level in {"system", "mechanism"}


@pytest.mark.parametrize("reason", NullResultReason)
def test_every_reason_is_explained_in_words(reason):
    assert reason.description
    assert reason.description != reason.name.replace("_", " ").lower()


def test_level_partition_is_correct():
    system = {
        NullResultReason.NO_SYSTEM,
        NullResultReason.NO_STRONG_CONNECTIVITY,
        NullResultReason.NO_WEAK_CONNECTIVITY,
        NullResultReason.MONAD_WITH_NO_SELFLOOP,
        NullResultReason.MONAD_WITH_SELFLOOP_DEFINED_TO_BE_ZERO_PHI,
        NullResultReason.NO_VALID_PARTITIONS,
        NullResultReason.NO_CAUSE,
        NullResultReason.NO_EFFECT,
        NullResultReason.NONUNIQUE_SYSTEM_STATE,
        NullResultReason.EMPTY_CAUSE_EFFECT_STRUCTURE,
        NullResultReason.NOT_COMPUTED,
    }
    mechanism = {
        NullResultReason.NO_PURVIEWS,
        NullResultReason.NO_POSITIVE_ALPHA,
        NullResultReason.NO_PARTITIONS,
        NullResultReason.EMPTY_PURVIEW,
        NullResultReason.UNREACHABLE_STATE,
        NullResultReason.REDUCIBLE_OVER_PARTITION,
        NullResultReason.OTHER_DIRECTION_REDUCIBLE,
        NullResultReason.CONNECTIVITY_REDUCIBLE,
        NullResultReason.TPM_REDUCIBLE,
    }
    assert {r for r in NullResultReason if r.level == "system"} == system
    assert {r for r in NullResultReason if r.level == "mechanism"} == mechanism
    assert system | mechanism == set(NullResultReason)


def test_other_direction_reducible_is_mechanism_level():
    assert NullResultReason.OTHER_DIRECTION_REDUCIBLE.level == "mechanism"


def test_explanation_describe_and_pandas():
    from pyphi.models.explanation import Explanation
    from pyphi.models.explanation import Finding

    expl = Explanation(
        subject="Φ_s = 0.0",
        level="system",
        findings=(
            Finding(
                kind="null_result",
                label="Reason",
                value=NullResultReason.NO_STRONG_CONNECTIVITY,
            ),
            Finding(kind="binding_direction", label="Binding direction", value="CAUSE"),
        ),
    )
    # repr/HTML render without error and mention the subject + reason.
    assert "Φ_s = 0.0" in repr(expl)
    # The card shows the reason in plain words, like the Analysis card;
    # the DataFrame keeps the enum name as a stable key.
    assert "not strongly connected" in str(expl)
    assert "NO_STRONG_CONNECTIVITY" not in str(expl)
    assert "<" in expl._repr_html_()  # HTML backend produced markup

    df = expl.to_pandas()
    assert list(df.columns) == ["level", "kind", "label", "value"]
    assert len(df) == 2
    assert df.iloc[0]["kind"] == "null_result"
    assert df.iloc[0]["value"] == "NO_STRONG_CONNECTIVITY"


def test_iit3_null_sia_carries_reason(s_empty):
    import pyphi
    from pyphi.conf import presets
    from pyphi.formalism import iit3

    with pyphi.config.override(**presets.iit3):
        analysis = iit3.sia(s_empty)
    assert analysis.phi == 0
    assert NullResultReason.NO_SYSTEM in (analysis.reasons or [])


def test_ac_null_sia_carries_reason():
    from pyphi import actual
    from pyphi import examples

    substrate = examples.actual_causation_substrate()
    # Over the OR-AND substrate this transition has an empty unpartitioned
    # account in the cause direction, so the AC SIA short-circuits to alpha = 0.
    transition = actual.Transition(substrate, (1, 0), (1, 0), (0,), (1,))
    sia = actual.sia(transition, Direction.CAUSE)
    assert float(sia.alpha) == 0
    assert NullResultReason.EMPTY_CAUSE_EFFECT_STRUCTURE in (sia.reasons or [])
    assert all(isinstance(r, NullResultReason) for r in sia.reasons)


def test_runner_up_retained_on_phi_positive_system(s):
    import pyphi
    from pyphi.conf import presets
    from pyphi.formalism import FORMALISM_REGISTRY
    from pyphi.formalism import iit3

    # IIT 4.0: a phi>0 system has a partition whose phi exceeds the MIP's.
    sia4 = FORMALISM_REGISTRY["IIT_4_0_2023"].evaluate_system(s)
    assert sia4.phi > 0
    assert sia4.runner_up is not None
    assert float(sia4.runner_up.phi) > float(sia4.phi)

    # IIT 3.0: same property along the distribution-distance path.
    with pyphi.config.override(**presets.iit3):
        sia3 = iit3.sia(s)
    assert sia3.phi > 0
    assert sia3.runner_up is not None
    assert float(sia3.runner_up.phi) > float(sia3.phi)


def test_iit4_sia_explain_short_circuit_and_positive(s, s_empty):
    from pyphi.formalism import FORMALISM_REGISTRY

    # Short-circuit: an empty system → a NO_SYSTEM null-result finding.
    null_sia = FORMALISM_REGISTRY["IIT_4_0_2023"].evaluate_system(s_empty)
    expl = null_sia.explain()
    assert expl.level == "system"
    assert any(f.kind == "null_result" for f in expl.findings)
    assert any(f.value is NullResultReason.NO_SYSTEM for f in expl.findings)

    # phi>0: winning partition + binding direction + runner-up/gap findings.
    sia = FORMALISM_REGISTRY["IIT_4_0_2023"].evaluate_system(s)
    expl = sia.explain()
    kinds = {f.kind for f in expl.findings}
    assert {"winning_partition", "binding_direction"} <= kinds
    assert sia.runner_up is not None
    gap = next(f for f in expl.findings if f.kind == "gap")
    # The runner-up is ranked by normalized φ (the default selection
    # quantity), so the gap is reported in normalized φ as well.
    assert float(gap.value) == pytest.approx(
        float(sia.runner_up.normalized_phi) - float(sia.normalized_phi)
    )


def test_iit3_sia_explain(s, s_empty):
    import pyphi
    from pyphi.conf import presets
    from pyphi.formalism import iit3

    with pyphi.config.override(**presets.iit3):
        sia = iit3.sia(s)
        null = iit3.sia(s_empty)

    expl = sia.explain()
    assert expl.level == "system"
    assert expl.subject.startswith("Φ")
    assert any(f.kind == "winning_partition" for f in expl.findings)
    assert any(f.kind == "gap" for f in expl.findings)

    null_expl = null.explain()
    assert any(f.value is NullResultReason.NO_SYSTEM for f in null_expl.findings)


def test_mechanism_explain(s):
    import pyphi
    from pyphi.conf import presets
    from pyphi.formalism import iit3

    with pyphi.config.override(**presets.iit3):
        distinction = iit3.concept(s, (1,))

    expl = distinction.explain()
    assert expl.level == "mechanism"
    # A distinction reports which direction (cause/effect) binds its phi.
    assert any(f.kind == "binding_direction" for f in expl.findings)

    # A MICE delegates to its RIA.
    mice_expl = distinction.cause.explain()
    assert mice_expl.level == "mechanism"
    assert any(f.kind == "winning_partition" for f in mice_expl.findings)


def test_ac_explain():
    from pyphi import actual
    from pyphi import examples

    # A null AC SIA explains its short-circuit reason.
    substrate = examples.actual_causation_substrate()
    null_t = actual.Transition(substrate, (1, 0), (1, 0), (0,), (1,))
    null_expl = actual.sia(null_t, Direction.CAUSE).explain()
    assert null_expl.level == "system"
    assert null_expl.subject == "𝒜 = 0.0"
    assert any(f.kind == "null_result" for f in null_expl.findings)

    # An account explains its causal links.
    t = examples.prevention_transition()
    account = actual.account(t, Direction.BIDIRECTIONAL)
    acc_expl = account.explain()
    assert acc_expl.level == "system"
    assert len(acc_expl.findings) == len(account)
    assert all(f.kind == "link" for f in acc_expl.findings)


def test_explain_is_total(s):
    """Every top-level result type returns a valid Explanation that renders
    and exports without error."""
    import pyphi
    from pyphi import actual
    from pyphi import examples
    from pyphi.conf import presets
    from pyphi.formalism import FORMALISM_REGISTRY
    from pyphi.formalism import iit3
    from pyphi.models.explanation import Explanation

    results = [FORMALISM_REGISTRY["IIT_4_0_2023"].evaluate_system(s)]
    with pyphi.config.override(**presets.iit3):
        results.append(iit3.sia(s))  # IIT3SystemIrreducibilityAnalysis
        distinction = iit3.concept(s, (1,))  # Distinction
        results.append(s.find_mip(Direction.CAUSE, (1,), (0,)))  # RIA
    results.append(distinction)
    results.append(distinction.cause)  # MICE

    transition = examples.prevention_transition()
    account = actual.account(transition, Direction.BIDIRECTIONAL)
    results.append(account)  # Account / DirectedAccount
    results.append(actual.sia(transition, Direction.BIDIRECTIONAL))  # AcSIA
    link = next(iter(account))
    results.append(link)  # CausalLink
    results.append(link.ria)  # AcRIA

    for result in results:
        name = type(result).__name__
        expl = result.explain()
        assert isinstance(expl, Explanation), name
        assert expl.level in {"system", "mechanism"}, name
        assert repr(expl)  # renders without error
        expl.to_pandas()  # exports without error


NOISE = 5.6e-16


class TestBindingDirectionTies:
    def test_finding_reports_tie(self):
        finding = binding_direction_finding(0.3, 0.3 + NOISE)
        assert finding.value == "TIED"

    def test_finding_reports_cause_when_strictly_smaller(self):
        finding = binding_direction_finding(0.2, 0.3)
        assert finding.value == "CAUSE"

    def test_finding_reports_effect_when_strictly_smaller(self):
        finding = binding_direction_finding(0.3, 0.2)
        assert finding.value == "EFFECT"

    def test_a_direction_that_was_not_evaluated_does_not_bind(self):
        assert binding_direction_finding(None, 0.0).value == "EFFECT"
        assert binding_direction_finding(0.0, None).value == "CAUSE"


@pytest.mark.parametrize(
    ("mechanism", "binding"),
    [
        ((1,), "EFFECT"),
        ((2,), "CAUSE"),
        # The effect is reducible, so the cause was not evaluated.
        ((0,), "EFFECT"),
        # The cause is reducible, so the effect was not evaluated.
        ((0, 1), "CAUSE"),
    ],
)
def test_a_distinction_is_explained_by_the_direction_with_the_smaller_phi(
    mechanism, binding
):
    system = pyphi.System(examples.basic_substrate(), (1, 0, 0))
    distinction = system.distinction(mechanism)
    with pyphi.config.override(shortcircuit_distinctions=False):
        both = system.distinction(mechanism)
    assert (both.cause.phi < both.effect.phi) == (binding == "CAUSE")

    direction, *others = distinction.explain().findings
    assert direction.value == binding
    assert others == list(distinction[Direction[binding]].explain().findings)


class TestRequirementBindingFinding:
    """Under IIT 4.0 (2026), φₛ = min{φ_c, φ_e, ii(s)}; when ii(s) is the
    minimum, explain() names the direction and term that set it."""

    @staticmethod
    def _sia(preset_name):
        from pyphi import examples
        from pyphi.conf import config
        from pyphi.conf import presets
        from pyphi.formalism import FORMALISM_REGISTRY
        from pyphi.system import System

        # The aB system of the Fig 1A logistic network: the requirement lowers
        # its φ_s from the published 0.17 to about 0.04
        # (docs/theory/intrinsic-information.md).
        system = System(examples.iit4_2023_fig1a_substrate(), (0, 1, 1), subset=(0, 1))
        with config.override(
            **presets.by_name[preset_name],
            validate_system_states=False,
            progress_bars=False,
        ):
            return FORMALISM_REGISTRY[preset_name].evaluate_system(system)

    def test_fires_when_ii_is_the_minimum_under_2026(self):
        from pyphi import numerics

        sia = self._sia("IIT_4_0_2026")
        assert numerics.eq(float(sia.phi), sia.intrinsic_information)
        finding = next(
            f for f in sia.explain().findings if f.kind == "requirement_binding"
        )
        assert finding.value == "differentiation (EFFECT)"
        assert finding.tone == "effect"
        detail = dict(finding.detail)
        assert detail["ii"] == pytest.approx(sia.intrinsic_information)
        # The named term is the only one whose value equals ii(s).
        assert {
            (name, direction.name)
            for name, values in (
                ("differentiation", sia.intrinsic_differentiation),
                ("specification", sia.intrinsic_specification),
            )
            for direction, value in values.items()
            if float(value) == pytest.approx(sia.intrinsic_information)
        } == {("differentiation", "EFFECT")}
        assert detail["differentiation"] == ("EFFECT",)
        assert "specification" not in detail
        assert "Requirement binds           differentiation (EFFECT)" in str(sia)

    def test_all_the_terms_that_are_equal_are_named(self):
        """A unit that usually keeps its state has as few alternatives for its cause as
        for its effect."""
        unit = pyphi.Substrate(np.array([[0.1], [0.9]]))
        with pyphi.config.override(**pyphi.iit4_2026):
            sia = pyphi.System(unit, (1,)).sia()
        (finding,) = (
            f for f in sia.explain().findings if f.kind == "requirement_binding"
        )
        assert finding.value == "differentiation (CAUSE, EFFECT)"
        assert dict(finding.detail)["differentiation"] == ("CAUSE", "EFFECT")
        assert finding.tone is None
        assert "Requirement binds           differentiation (CAUSE, EFFECT)" in str(sia)

    def test_a_term_of_each_kind_can_limit_phi(self):
        finding = requirement_binding_finding(
            0.5,
            0.5,
            specification={Direction.CAUSE: 0.5, Direction.EFFECT: 0.7},
            differentiation={Direction.CAUSE: 0.6, Direction.EFFECT: 0.5},
        )
        assert finding.value == "differentiation (EFFECT), specification (CAUSE)"

    def test_never_fires_under_2023(self):
        sia = self._sia("IIT_4_0_2023")
        assert not any(f.kind == "requirement_binding" for f in sia.explain().findings)

    def test_absent_when_integration_binds(self):
        """A system whose φ_s is strictly below ii(s) carries no finding: the
        whole Fig 1A system, where φ_c = 0.134 < ii(s) = 0.719."""
        from pyphi import examples
        from pyphi import numerics
        from pyphi.conf import config
        from pyphi.conf import presets
        from pyphi.formalism import FORMALISM_REGISTRY

        with config.override(
            **presets.iit4_2026, validate_system_states=False, progress_bars=False
        ):
            sia = FORMALISM_REGISTRY["IIT_4_0_2026"].evaluate_system(
                examples.iit4_2023_fig1a_system()
            )
        if numerics.eq(float(sia.phi), sia.intrinsic_information):
            pytest.skip("the fixture binds on ii; pick another")
        assert not any(f.kind == "requirement_binding" for f in sia.explain().findings)


def test_a_structure_explains_itself_as_its_analysis_does():
    with IIT_4_CONFIG:
        analysis = pyphi.analyze(examples.basic_substrate(), (1, 0, 0))
        assert analysis.ces.explain() == analysis.explain()


def test_a_complex_explains_what_it_excludes():
    with IIT_4_CONFIG:
        found = examples.basic_substrate().maximal_complex((1, 0, 0))
    assert {"is_maximal", "n_excluded"} <= {f.kind for f in found.explain().findings}
