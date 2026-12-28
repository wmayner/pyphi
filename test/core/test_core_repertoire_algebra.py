"""Tests for pyphi.core.repertoire_algebra — stateless repertoire functions."""

from __future__ import annotations

import pytest

from pyphi import Direction


@pytest.fixture
def cs():
    from pyphi import examples
    from pyphi.system import System

    return System(
        substrate=examples.basic_substrate(),
        state=(1, 0, 0),
        subset=(0, 1, 2),
    )


def test_forward_cause_repertoire_single_state_poisons_uncomputed(cs) -> None:
    """With ``purview_state`` given, only that state's entry is computed; the
    rest must be NaN, never uninitialized memory."""
    import numpy as np

    from pyphi.core import repertoire_algebra as ra

    rep = ra.forward_cause_repertoire(cs, (0, 1, 2), (0, 1, 2), (0, 0, 0)).squeeze()
    assert np.isfinite(rep[(0, 0, 0)])
    unwritten = [s for s in np.ndindex(rep.shape) if s != (0, 0, 0)]
    assert all(np.isnan(rep[s]) for s in unwritten)


def test_effect_repertoire_rejects_wrong_length_mechanism_state(cs) -> None:
    """A ``mechanism_state`` whose length differs from the mechanism must raise,
    not silently truncate the pairing."""
    from pyphi.core import repertoire_algebra as ra

    with pytest.raises(ValueError, match="mechanism_state"):
        ra.effect_repertoire(cs, (0, 2), (0, 1, 2), mechanism_state=(1,))
    with pytest.raises(ValueError, match="mechanism_state"):
        ra.effect_repertoire(cs, (0, 2), (0, 1, 2), mechanism_state=(1, 0, 1, 1))


def test_cached_repertoire_is_read_only():
    """A caller must not be able to change the repertoire that the system keeps."""
    import numpy as np

    from pyphi import examples

    system = examples.basic_system()
    r = system.cause_repertoire((0,), (1,))
    with pytest.raises(ValueError, match="read-only"):
        r[...] = 99.0
    again = system.cause_repertoire((0,), (1,))
    assert np.array_equal(again, r)


def test_effect_repertoire_is_read_only():
    from pyphi import examples

    system = examples.basic_system()
    r = system.effect_repertoire((0,), (1,))
    with pytest.raises(ValueError, match="read-only"):
        r[...] = 99.0


def test_intrinsic_specification_collects_noise_tied_states() -> None:
    """States within ``config.numerics.precision`` of the maximum join the
    tie family, even when their float values differ by ulp-level noise."""
    import pyphi
    from pyphi import examples
    from pyphi.conf import presets
    from pyphi.measures.distribution import resolve_mechanism_measure

    with pyphi.config.override(**presets.iit4_2026):
        measure = resolve_mechanism_measure(
            pyphi.config.formalism.iit.specification_measure
        )
        system = examples.iit4_2023_fig1a_system()
        spec = system.intrinsic_specification(
            Direction.EFFECT, (2,), (0, 2), specification_measure=measure
        )
    # (1, 1) computes 2 ulp below (0, 1); both belong to the tie family.
    assert spec.state == (0, 1)
    assert sorted(t.state for t in spec.ties) == [(0, 1), (1, 1)]


def test_intrinsic_specification_winner_is_first_enumerated_tied_state() -> None:
    """The winner is the first tied state in enumeration order — not the raw
    float argmax — and the runner-up is never the winner itself."""
    import pyphi
    from pyphi import examples
    from pyphi.conf import presets
    from pyphi.measures.distribution import resolve_mechanism_measure

    with pyphi.config.override(**presets.iit4_2026):
        measure = resolve_mechanism_measure(
            pyphi.config.formalism.iit.specification_measure
        )
        system = examples.iit4_2023_fig1a_system()
        # (1, 1) ties the raw argmax (0, 1) within precision; enumerating it
        # first makes it the winner under enumeration-order selection.
        spec = system.intrinsic_specification(
            Direction.EFFECT,
            (2,),
            (0, 2),
            specification_measure=measure,
            states=[(1, 1), (0, 1), (1, 0), (0, 0)],
        )
    assert spec.state == (1, 1)
    assert spec.runner_up_state == (0, 1)
    assert spec.runner_up_state != spec.state


def test_forward_cause_repertoire_purview_order_independent() -> None:
    """The repertoire does not depend on the order of the purview tuple."""
    import numpy as np

    from pyphi import Substrate
    from pyphi import System

    rng = np.random.default_rng(42)
    substrate = Substrate(rng.random((2, 2, 2, 3)))
    system = System(substrate, (1, 0, 1))
    a = system.forward_repertoire(Direction.CAUSE, (0,), (1, 2), None)
    b = system.forward_repertoire(Direction.CAUSE, (0,), (2, 1), None)
    assert np.allclose(a, b)


def test_forward_cause_repertoire_of_an_empty_purview_averages_all_inputs() -> None:
    """It is the probability of the mechanism's state, with every input averaged out.

    Unit A is an OR gate that is on, C an XOR gate that is off, and B copies C and is
    off (Albantakis et al. 2023, Eqs. 30 and 32, with an empty purview).
    """
    from pyphi import examples

    system = examples.basic_system()
    assert system.state == (1, 0, 0)
    for mechanism, expected in {
        (): 1.0,
        (0,): 3 / 4,
        (1,): 1 / 2,
        (0, 1): 3 / 8,
        (0, 1, 2): 3 / 16,
    }.items():
        assert system.forward_probability(Direction.CAUSE, mechanism, (), ()) == expected
        for full in (
            system.forward_repertoire(Direction.CAUSE, mechanism, ()),
            system.unconstrained_forward_repertoire(Direction.CAUSE, mechanism, ()),
        ):
            assert full.shape == (1, 1, 1)
            assert full.item() == expected
        assert system.cause_repertoire(mechanism, ()).item() == 1.0


def test_cause_repertoire_rejects_state_override_kwargs() -> None:
    """State-override keyword arguments are rejected loudly on the cause
    side rather than silently ignored."""
    import pytest

    from pyphi import examples

    system = examples.basic_system()
    with pytest.raises(TypeError, match="unexpected keyword"):
        system.cause_repertoire((0,), (1,), mechanism_state=(1,))
