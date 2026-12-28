"""End-to-end A17 regression tests for reversed integer state alphabets.

With state-space labels ``(1, 0)``, positional index ``0`` has label ``1`` and
index ``1`` has label ``0``. Re-coercing an already-indexed state tuple flips
``(0, 0)`` into ``(1, 1)``. These tests pin serialization, all-state sweeps,
and distributed campaigns against double-decoding.
"""

from __future__ import annotations

import numpy as np
import pytest

from pyphi import Substrate
from pyphi import System
from pyphi import serialize
from pyphi import sweep
from pyphi.campaign import Campaign
from pyphi.core.tpm.factored import FactoredTPM


def _reversed_alphabet_substrate() -> Substrate:
    # Two stochastic units whose state-space labels are reversed: (1, 0).
    # Make index (0, 0) and index (1, 1) asymmetric so any flip changes φ_s.
    f0 = np.array(
        [
            [[0.85, 0.15], [0.25, 0.75]],
            [[0.60, 0.40], [0.10, 0.90]],
        ]
    )
    f1 = np.array(
        [
            [[0.80, 0.20], [0.35, 0.65]],
            [[0.30, 0.70], [0.90, 0.10]],
        ]
    )
    factored = FactoredTPM(factors=[f0, f1], state_space=((1, 0), (1, 0)))
    return Substrate(factored, cm=np.ones((2, 2), dtype=int), unit_labels=("A", "B"))


@pytest.mark.parametrize("fmt", ["json", "msgpack"])
def test_system_roundtrip_preserves_reversed_integer_alphabet_state(fmt: str) -> None:
    sub = _reversed_alphabet_substrate()
    # Label (1, 1) corresponds to positional index (0, 0).
    sys = System(sub, (1, 1))
    assert sys.state == (0, 0)
    restored = serialize.loads(serialize.dumps(sys, format=fmt), format=fmt)
    assert restored.state == (0, 0)
    assert restored == sys


def test_all_state_sweep_does_not_double_decode_reversed_alphabet() -> None:
    sub = _reversed_alphabet_substrate()
    res = sweep(
        sub,
        states="all",
        subsets="full",
        formalisms=["IIT_4_0_2026"],
        compute="sia",
        parallel=False,
        progress=False,
    )
    assert len(res.results) == 4
    for row, sia in zip(res.df.itertuples(index=False), res.results, strict=True):
        expected = System.from_indices(sub, row.state).sia(formalism="IIT_4_0_2026")
        assert sia.phi == pytest.approx(expected.phi)


def test_campaign_preserves_reversed_integer_alphabet_state(tmp_path) -> None:
    from pyphi.campaign.runner import run_task

    sub = _reversed_alphabet_substrate()
    expected = System.from_indices(sub, (0, 0)).sia(formalism="IIT_4_0_2026")
    # Pass the label (1, 1) which resolves to positional index (0, 0).
    campaign_dir = tmp_path / "rev_alpha"
    Campaign.sweep(
        sub,
        states=[(1, 1)],
        subsets="full",
        formalisms=["IIT_4_0_2026"],
        compute="sia",
        units_per_job=100,
    ).write(campaign_dir)
    for task_file in sorted((campaign_dir / "tasks").glob("task-*.json.gz")):
        run_task(
            task_file,
            substrates_dir=campaign_dir / "substrates",
            outputs_dir=campaign_dir / "outputs",
        )
    collected = Campaign.open(campaign_dir).collect()
    assert len(collected.results) == 1
    assert collected.df.iloc[0]["state"] == (0, 0)
    assert collected.results[0].phi == pytest.approx(expected.phi)
