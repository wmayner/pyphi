"""Regression tests for Phase A core spine, IIT 3.0, and root utilities."""

from __future__ import annotations

import numpy as np
import pytest

import pyphi
from pyphi import Direction
from pyphi import Substrate
from pyphi import System
from pyphi import config
from pyphi import examples
from pyphi import validate
from pyphi.deferred.deferred_import import _DeferredModule
from pyphi.exceptions import MissingOptionalDependenciesError
from pyphi.formalism import iit3
from pyphi.macro.system import MacroSystem
from pyphi.macro.units import MacroUnit
from pyphi.macro.units import coarse_grain
from pyphi.models.partitions import DirectedBipartition
from pyphi.models.partitions import NullCut
from test.conftest import IIT_3_CONFIG
from test.conftest import IIT_4_CONFIG
from test.conftest import skip_if_no_emd_backend


def test_direction_bidirectional_flip_raises():
    assert Direction.CAUSE.flip() is Direction.EFFECT
    assert Direction.EFFECT.flip() is Direction.CAUSE
    with pytest.raises(ValueError):
        Direction.BIDIRECTIONAL.flip()


def test_apply_partition_skips_redundant_reachability_and_isolates_caches(monkeypatch):
    with IIT_4_CONFIG:
        sub = examples.basic_substrate()
        sys = System(sub, (1, 1, 0))
        _ = hash(sys)
        _ = sys._fingerprint
        _ = sys.cm

        calls = 0
        orig = validate.state_reachable

        def spy(s):
            nonlocal calls
            calls += 1
            return orig(s)

        monkeypatch.setattr(validate, "state_reachable", spy)
        part = DirectedBipartition(Direction.CAUSE, (0,), (1, 2))
        cut_sys = sys.apply_partition(part)
        assert calls == 0
        assert cut_sys.partition == part
        assert cut_sys.is_partitioned is True
        assert cut_sys != sys
        assert hash(cut_sys) != hash(sys)
        assert cut_sys._fingerprint != sys._fingerprint
        assert not np.array_equal(cut_sys.cm, sys.cm)
        assert cut_sys.effect_marginal is sys.effect_marginal
        assert cut_sys.cause_marginal is sys.cause_marginal

        # Applying None restores a NullCut equal to the unpartitioned system.
        uncut = cut_sys.apply_partition(None)  # type: ignore[arg-type]
        assert isinstance(uncut.partition, NullCut)
        assert uncut == sys
        assert hash(uncut) == hash(sys)

        # Mismatched partition indices are still rejected.
        bad = DirectedBipartition(Direction.CAUSE, (0,), (1,))
        with pytest.raises(ValueError, match="not equal to"):
            sys.apply_partition(bad)


def test_apply_partition_rechecks_reachability_when_conditioning_changes():
    from pyphi.exceptions import StateUnreachableForwardsError

    sub = examples.basic_substrate()
    part = DirectedBipartition(Direction.CAUSE, (0,), (1,))
    with IIT_4_CONFIG:
        # (1, 1, 0) on subset (0, 1) is reachable under CAUSAL_MARGINALIZATION
        # but unreachable when holding background C=0 fixed; apply_partition
        # must recheck reachability under the new conditioning.
        sys_unreach = System(sub, (1, 1, 0), subset=(0, 1))
        with (
            config.override(background_conditioning="CONDITION_CURRENT_STATE"),
            pytest.raises(StateUnreachableForwardsError),
        ):
            sys_unreach.apply_partition(part)

        # (1, 0, 0) on subset (0, 1) is reachable under both conventions;
        # switching conditioning rechecks and updates _checked_conditioning.
        sys_reach = System(sub, (1, 0, 0), subset=(0, 1))
        with config.override(background_conditioning="CONDITION_CURRENT_STATE"):
            cut_sys = sys_reach.apply_partition(part)
            assert cut_sys._checked_conditioning == "CONDITION_CURRENT_STATE"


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


def test_substrate_and_system_hash_caching():
    sub1 = examples.basic_substrate()
    sub2 = examples.basic_substrate()
    assert sub1 == sub2
    assert hash(sub1) == hash(sub2)
    assert sub1._hash == hash(sub1)

    with IIT_4_CONFIG:
        s1 = System(sub1, (1, 1, 0))
        s2 = System(sub2, (1, 1, 0))
        assert s1 == s2
        assert hash(s1) == hash(s2)
        assert s1.__dict__["_hash"] == hash(s1)


def test_evaluate_candidates_total_uses_causally_significant_units(monkeypatch):
    # Unit 2 is disconnected; only units {0, 1} are causally significant -> total = 3.
    f0 = np.array([[0.8, 0.2], [0.3, 0.7]])
    f1 = np.array([[0.7, 0.3], [0.2, 0.8]])
    f2 = np.array([0.5, 0.5])
    sub = Substrate.from_factors([f0, f1, f2], [(1,), (0,), ()])
    seen_total = []
    real_mr = pyphi.parallel.map_reduce

    def spy_mr(*args, **kwargs):
        seen_total.append(kwargs.get("total"))
        return real_mr(*args, **kwargs)

    monkeypatch.setattr(pyphi.parallel, "map_reduce", spy_mr)
    with IIT_4_CONFIG, config.override(progress_bars=False):
        sub.all_sias((0, 0, 0))
    assert seen_total == [3]


@skip_if_no_emd_backend
def test_iit3_evaluate_partition_deterministic_order_and_nonzero_monad():
    with (
        IIT_3_CONFIG,
        config.override(
            assume_partitions_cannot_create_new_concepts=False,
            progress_bars=False,
        ),
    ):
        sub = examples.basic_substrate()
        sys = System(sub, (1, 1, 0))
        unpart = iit3._compute_distinctions(sys)
        part = DirectedBipartition(Direction.CAUSE, (0,), (1, 2))
        res1 = iit3.evaluate_partition(part, sys, unpart)
        res2 = iit3.evaluate_partition(part, sys, unpart)
        assert tuple(res1.partitioned_distinctions.mechanisms) == tuple(
            res2.partitioned_distinctions.mechanisms
        )
        mechs = list(res1.partitioned_distinctions.mechanisms)
        assert mechs == sorted(mechs, key=lambda m: (len(m), m))

    # Single micro unit at non-zero index (1,) with self-loop toggled.
    f0 = np.array([0.5, 0.5])
    f1 = np.array([[0.8, 0.2], [0.2, 0.8]])
    monad_sub = Substrate.from_factors([f0, f1], [(), (1,)])
    with (
        IIT_3_CONFIG,
        config.override(
            single_micro_units_with_selfloops_have_phi=False,
            progress_bars=False,
        ),
    ):
        sia_off = System(monad_sub, (0, 0), subset=(1,)).sia()
        assert sia_off.phi == 0
    with (
        IIT_3_CONFIG,
        config.override(
            single_micro_units_with_selfloops_have_phi=True,
            progress_bars=False,
        ),
    ):
        sia_on = System(monad_sub, (0, 0), subset=(1,)).sia()
        assert sia_on.phi > 0


def test_deferred_module_missing_dependency_error():
    missing = _DeferredModule("_pyphi_nonexistent_optional_pkg", extra="visualize")
    with pytest.raises(MissingOptionalDependenciesError, match="visualize"):
        _ = missing.something
