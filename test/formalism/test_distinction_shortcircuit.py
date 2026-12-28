"""Tests for distinction-level reducibility short-circuiting
(``formalism.iit.shortcircuit_distinctions``)."""

import numpy as np
import pytest

import pyphi
from pyphi import examples
from pyphi import numerics
from pyphi.conf.formalism import IITConfig
from pyphi.direction import Direction
from pyphi.formalism import queries
from pyphi.models import MaximallyIrreducibleCause
from pyphi.models import _null_ria
from pyphi.models.explanation import NullResultReason
from pyphi.substrate import Substrate
from pyphi.system import System
from test.conftest import IIT_3_CONFIG
from test.conftest import IIT_4_CONFIG


@pytest.fixture(autouse=True)
def _pin_formalism():
    with IIT_4_CONFIG, pyphi.config.override(progress_bars=False):
        yield


def test_shortcircuit_distinctions_default_true():
    assert IITConfig().shortcircuit_distinctions is True


def test_shortcircuit_distinctions_must_be_bool():
    with pytest.raises(ValueError, match="shortcircuit_distinctions"):
        IITConfig(shortcircuit_distinctions="yes")


def test_presets_carry_shortcircuit_distinctions():
    from pyphi.conf import presets

    for preset in (presets.iit3, presets.iit4_2023, presets.iit4_2026):
        assert preset["iit"].shortcircuit_distinctions is True


@pytest.fixture
def sink_system():
    """A → B → C chain; C has no outputs, so a mechanism containing only C
    has an empty candidate effect-purview set. A takes no inputs and is
    always 0; B copies A; C copies B."""
    # fmt: off
    tpm = np.array([
        [0, 0, 0],
        [0, 1, 0],
        [0, 0, 1],
        [0, 1, 1],
        [0, 0, 0],
        [0, 1, 0],
        [0, 0, 1],
        [0, 1, 1],
    ])
    cm = np.array([
        [0, 1, 0],
        [0, 0, 1],
        [0, 0, 0],
    ])
    # fmt: on
    substrate = Substrate(tpm, cm=cm, unit_labels=("A", "B", "C"))
    return System(substrate, (0, 0, 0))


def _recording_find_mice(monkeypatch):
    """Wrap queries.find_mice to record the directions it is called with."""
    calls = []
    real = queries.find_mice

    def recording(cs, direction, mechanism, **kwargs):
        calls.append(direction)
        return real(cs, direction, mechanism, **kwargs)

    monkeypatch.setattr(queries, "find_mice", recording)
    return calls


def test_cause_search_skipped_when_effect_trivially_reducible(sink_system, monkeypatch):
    calls = _recording_find_mice(monkeypatch)
    d = queries.distinction(sink_system, (2,))
    assert Direction.CAUSE not in calls
    assert not numerics.is_positive(d.phi)
    assert tuple(d.effect.reasons) == (NullResultReason.CONNECTIVITY_REDUCIBLE,)
    assert tuple(d.cause.reasons) == (NullResultReason.OTHER_DIRECTION_REDUCIBLE,)


def test_effect_search_skipped_when_cause_phi_zero(monkeypatch):
    calls = []
    real = queries.find_mice

    def zero_cause(cs, direction, mechanism, **kwargs):
        calls.append(direction)
        if direction == Direction.CAUSE:
            return MaximallyIrreducibleCause.from_analysis(
                _null_ria(
                    Direction.CAUSE,
                    mechanism,
                    (0,),
                    reasons=(NullResultReason.REDUCIBLE_OVER_PARTITION,),
                )
            )
        return real(cs, direction, mechanism, **kwargs)

    monkeypatch.setattr(queries, "find_mice", zero_cause)
    # Unit 1 has candidate effect purviews, so the cause is searched first.
    system = examples.basic_system()
    d = queries.distinction(system, (1,))
    assert calls == [Direction.CAUSE]
    assert not numerics.is_positive(d.phi)
    assert tuple(d.effect.reasons) == (NullResultReason.OTHER_DIRECTION_REDUCIBLE,)


def test_flag_off_evaluates_both_directions(sink_system, monkeypatch):
    calls = _recording_find_mice(monkeypatch)
    with pyphi.config.override(shortcircuit_distinctions=False):
        d = queries.distinction(sink_system, (2,))
    assert Direction.CAUSE in calls
    assert Direction.EFFECT in calls
    assert NullResultReason.OTHER_DIRECTION_REDUCIBLE not in (d.cause.reasons or ())
    assert tuple(d.effect.reasons) == (NullResultReason.CONNECTIVITY_REDUCIBLE,)


def test_ces_identical_with_and_without_shortcircuit():
    system = examples.basic_system()
    with pyphi.config.override(shortcircuit_distinctions=True):
        on = list(system.all_distinctions())
    with pyphi.config.override(shortcircuit_distinctions=False):
        off = list(system.all_distinctions())
    assert on == off


def test_iit3_concept_shortcircuits(sink_system, monkeypatch):
    calls = _recording_find_mice(monkeypatch)
    from pyphi.formalism import iit3

    with IIT_3_CONFIG, pyphi.config.override(progress_bars=False):
        c = iit3.concept(sink_system, (2,))
    assert Direction.CAUSE not in calls
    assert tuple(c.cause.reasons) == (NullResultReason.OTHER_DIRECTION_REDUCIBLE,)


def test_iit3_sia_unchanged_by_shortcircuit():
    """Confirmation experiment for the spec's verification point: the IIT 3.0
    partitioned-constellation path consumes nothing from skipped MICEs, so the
    SIA is identical with the flag on and off."""
    with IIT_3_CONFIG, pyphi.config.override(progress_bars=False):
        system = examples.basic_system()
        with pyphi.config.override(shortcircuit_distinctions=True):
            sia_on = system.sia()
        with pyphi.config.override(shortcircuit_distinctions=False):
            sia_off = system.sia()
    assert numerics.eq(sia_on.phi, sia_off.phi)
    assert sia_on.partition == sia_off.partition


def test_phi_skips_effect_mip_when_cause_phi_zero(sink_system, monkeypatch):
    calls = []
    real = queries.phi_effect_mip

    def recording(cs, mechanism, purview, **kwargs):
        calls.append((mechanism, purview))
        return real(cs, mechanism, purview, **kwargs)

    monkeypatch.setattr(queries, "phi_effect_mip", recording)
    # Purview (0,) is not a potential cause purview of mechanism (2,)
    # (A receives no edge from C), so the cause MIP is null with φ = 0.
    result = queries.phi(sink_system, (2,), (0,))
    assert result == 0
    assert calls == []


class TestNullMiceCarrySystemContext:
    """Null MICEs from short-circuited (reducible) distinctions must carry
    the system's node labels and mechanism state so display and export work
    exactly as they do for fully evaluated distinctions."""

    def _assert_displayable(self, distinction):
        repr(distinction)
        assert distinction.mechanism_label
        distinction.to_pandas()
        pyphi.serialize.dumps(distinction)

    def test_effect_shortcircuited_distinction_displays(self):
        from pyphi.conf import presets

        with pyphi.config.override(**presets.iit4_2026, progress_bars=False):
            substrate = examples.basic_substrate()
            system = System(substrate, (1, 0, 0), subset=substrate.unit_indices)
            distinction = system.distinction((0, 1))
        assert float(distinction.phi) == 0.0
        assert distinction.cause.unit_labels == distinction.effect.unit_labels
        self._assert_displayable(distinction)

    def test_both_null_distinction_displays(self):
        from pyphi.conf import presets

        with pyphi.config.override(**presets.iit4_2026, progress_bars=False):
            substrate = examples.basic_substrate()
            system = System(substrate, (0, 0, 0), subset=substrate.unit_indices)
            distinction = system.distinction((0, 2))
        assert float(distinction.phi) == 0.0
        self._assert_displayable(distinction)

    def test_null_mice_mechanism_state_matches_system_state(self):
        from pyphi.conf import presets
        from pyphi.utils import state_of

        with pyphi.config.override(**presets.iit4_2026, progress_bars=False):
            substrate = examples.basic_substrate()
            system = System(substrate, (1, 0, 0), subset=substrate.unit_indices)
            distinction = system.distinction((0, 1))
        expected = state_of((0, 1), system.state)
        assert distinction.mechanism_state == expected


def test_connectivity_shortcut_is_named_on_the_mice(sink_system):
    """A mechanism with no linked purview reports the connectivity shortcut.

    φ stays 0 and the purview stays empty; the reason is what tells a caller
    that the search was skipped because of connectivity rather than because
    the mechanism itself was empty.
    """
    effect = sink_system.find_mice(Direction.EFFECT, (2,))
    assert float(effect.phi) == 0.0
    assert effect.purview == ()
    assert tuple(effect.reasons) == (NullResultReason.CONNECTIVITY_REDUCIBLE,)
    # The result card and its explanation both give the reason in plain words.
    for text in (str(effect), str(effect.explain())):
        assert "connectivity alone makes every purview reducible" in text
        assert "NullResultReason" not in text

    # An explicit purview that connectivity rules out is the same shortcut.
    ruled_out = sink_system.find_mice(Direction.EFFECT, (2,), purviews=[(0,)])
    assert tuple(ruled_out.reasons) == (NullResultReason.CONNECTIVITY_REDUCIBLE,)

    # An explicit list with no purview in it is not a connectivity decision.
    absent = sink_system.find_mice(Direction.EFFECT, (2,), purviews=[()])
    assert tuple(absent.reasons) == (NullResultReason.NO_PURVIEWS,)

    # An empty mechanism has no purview to judge by connectivity.
    empty = sink_system.find_mice(Direction.EFFECT, ())
    assert tuple(empty.reasons) == (NullResultReason.NO_PURVIEWS,)
    assert "no candidate purview" in str(empty.explain())

    # A mechanism that does have an effect purview is not labeled this way.
    linked = sink_system.find_mice(Direction.EFFECT, (0,))
    assert linked.purview == (1,)
    assert linked.reasons is None

    restored = pyphi.serialize.loads(pyphi.serialize.dumps(effect))
    assert tuple(restored.reasons) == (NullResultReason.CONNECTIVITY_REDUCIBLE,)


@pytest.mark.parametrize("preset", [IIT_3_CONFIG, IIT_4_CONFIG])
def test_an_empty_purview_is_named(preset):
    with preset:
        mip = examples.basic_system().find_mip(Direction.CAUSE, (0,), ())
    assert mip.phi == 0
    assert tuple(mip.reasons) == (NullResultReason.EMPTY_PURVIEW,)


def test_an_unreachable_state_is_named():
    # A copies C and B inverts it, so nothing can be the cause of A = B = 1.
    tpm = [[c, 1 - c, c] for _, _, c in pyphi.utils.all_states(3)]
    with IIT_3_CONFIG, pyphi.config.override(validate_system_states=False):
        system = System(Substrate(tpm), (1, 1, 0))
        for result in (
            system.find_mip(Direction.CAUSE, (0, 1), (2,)),
            system.mic((0, 1)),
        ):
            assert result.phi == 0
            assert tuple(result.reasons) == (NullResultReason.UNREACHABLE_STATE,)
            assert "unreachable state" in str(result.explain())
