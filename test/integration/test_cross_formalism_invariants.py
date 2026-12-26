"""Cross-formalism invariants and counterexamples.

On the generated substrates the 2026 intrinsic-information cap keeps φₛ
at or below the corresponding 2023 value. The two-unit example shows
that IIT 3.0 and IIT 4.0 can disagree on reducibility.

For the same mechanism, purview, state and partition, GID multiplies
the actual-causation log ratio by selectivity. Positive selectivity
therefore preserves its sign.

The fixed 2023 reference uses directed bipartitions. See
``scripts/gen_iit4_2023_byte_match_oracle.py`` for the reference commit,
inputs and regeneration commands.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest
from hypothesis import assume
from hypothesis import given
from hypothesis import settings
from hypothesis import strategies as st

from pyphi import Substrate
from pyphi import System
from pyphi import actual
from pyphi.conf import config
from pyphi.conf import presets
from pyphi.conf.formalism import IITConfig
from pyphi.direction import Direction
from pyphi.formalism import iit3
from pyphi.formalism.actual_causation.compute import probability_distance
from pyphi.measures.distribution import generalized_intrinsic_difference
from pyphi.partition import mechanism_partitions
from test.hypothesis_utils import binary_transition
from test.hypothesis_utils import example_budget
from test.hypothesis_utils import unit_subset

_ZERO = 1e-9

_ORACLE_PATH = Path(__file__).parent.parent / "data" / "iit4_2023_byte_match_oracle.json"


def _iit4_phi(substrate: Substrate, state: tuple[int, ...], preset: dict) -> float:
    """System phi via the active IIT 4.0 formalism (``System.sia``)."""
    with config.override(**preset):
        return float(System(substrate, state).sia().phi)


def _iit3_phi(substrate: Substrate, state: tuple[int, ...]) -> float:
    """System phi via the genuine IIT 3.0 SIA (``System.sia`` is 4.0-only)."""
    with config.override(**presets.iit3):
        return float(iit3.sia(System(substrate, state)).phi)


class TestCapMonotonicityAcrossVersions:
    """The 2026 ii(s) cap never raises system phi above the 2023 value."""

    @settings(max_examples=example_budget(30), deadline=None)
    @given(data=st.data())
    def test_phi_2026_le_phi_2023(self, data) -> None:
        substrate, _, state = data.draw(binary_transition())
        phi_2023 = _iit4_phi(substrate, state, presets.iit4_2023)
        phi_2026 = _iit4_phi(substrate, state, presets.iit4_2026)
        assert phi_2026 <= phi_2023 + _ZERO, (
            f"2026 cap raised phi above 2023: phi_2026={phi_2026} > "
            f"phi_2023={phi_2023} (state={state})"
        )

    def test_phi_2026_le_phi_2023_regression(self) -> None:
        """Deterministic guard for the Eq-23 cap MIP-selection bug.

        A 2-node substrate where the per-partition cap once shifted the system
        MIP and produced ``phi_2026 > phi_2023`` (0.301 vs 0.172). With the cap
        applied to the 4.0-selected MIP, the cap can only lower phi.
        """
        substrate = Substrate(
            np.array([[0.0, 0.75], [0.5, 0.5], [0.75, 0.25], [0.0, 0.75]]),
            cm=np.ones((2, 2), dtype=int),
        )
        state = (0, 1)
        phi_2023 = _iit4_phi(substrate, state, presets.iit4_2023)
        phi_2026 = _iit4_phi(substrate, state, presets.iit4_2026)
        assert phi_2026 <= phi_2023 + _ZERO, (
            f"cap regression: phi_2026={phi_2026} > phi_2023={phi_2023}"
        )


class TestReducibilityDivergence:
    """IIT 3.0 and IIT 4.0 do NOT agree on reducibility — pinned witness."""

    # At (0, 0) this fully connected pair has φ > 0 in IIT 3.0 and φₛ = 0 in 2023.
    _TPM = np.array([[1.0, 0.75], [0.75, 1.0], [0.5, 0.75], [1.0, 0.25]])
    _STATE = (0, 0)

    @pytest.mark.emd
    def test_iit3_irreducible_where_iit4_reducible(self) -> None:
        substrate = Substrate(self._TPM, cm=np.ones((2, 2), dtype=int))
        phi_3 = _iit3_phi(substrate, self._STATE)
        phi_4 = _iit4_phi(substrate, self._STATE, presets.iit4_2023)
        assert phi_3 > 1e-3, f"expected IIT 3.0 phi > 0, got {phi_3}"
        assert phi_4 < _ZERO, f"expected IIT 4.0 phi = 0, got {phi_4}"


_REFERENCE_ATOL = 1e-12


def _sign(x: float) -> int:
    """Sign of ``x`` rounded to 12 decimals (sub-tolerance values count as 0)."""
    return int(np.sign(round(x, 12)))


def _check_ac_iit_sign_agreement(
    transition: actual.Transition,
    direction: Direction,
    mechanism: tuple[int, ...],
    purview: tuple[int, ...],
) -> int:
    """Assert AC alpha and IIT GID agree in sign over every mechanism partition.

    Returns the number of (non-degenerate) partitions checked so callers can
    guard against a vacuously-passing case.
    """
    p = float(transition.probability(direction, mechanism, purview))
    selectivity = transition.repertoire(direction, (), purview)
    selectivity_at_state = float(transition.probability(direction, (), purview))
    forward = transition.repertoire(direction, mechanism, purview)

    checked = 0
    for partition in mechanism_partitions(mechanism, purview, transition.unit_labels):
        q = float(transition.partitioned_probability(direction, partition))
        # PMI is undefined when either probability is zero; AC short-circuits
        # these to a reducible (alpha=0) verdict, so they carry no sign.
        if p <= _ZERO or q <= _ZERO:
            continue
        # AC alpha allowing negatives (the "preventative cause" sign).
        alpha = probability_distance(p, q, measure="PMI")
        # IIT GID at the actual purview state, via the real measure.
        partitioned = transition.partitioned_repertoire(direction, partition)
        gid_array = generalized_intrinsic_difference(forward, partitioned, selectivity)
        gid_at_state = float(transition.state_probability(direction, gid_array, purview))

        # Structural identity: GID = selectivity * informativeness, and the AC
        # alpha *is* that informativeness (same p, q).
        assert gid_at_state == pytest.approx(selectivity_at_state * alpha, abs=1e-9), (
            f"GID != selectivity*alpha for {direction} mech={mechanism} "
            f"purview={purview}: gid={gid_at_state} sel={selectivity_at_state} "
            f"alpha={alpha}"
        )
        # Sign-agreement corollary (selectivity >= 0 cannot flip the sign).
        if selectivity_at_state > _ZERO:
            assert _sign(gid_at_state) == _sign(alpha), (
                f"sign disagreement for {direction} mech={mechanism} "
                f"purview={purview}: alpha={alpha} gid={gid_at_state}"
            )
        checked += 1
    return checked


class TestAcIitSignAgreement:
    """Compare signs at fixed states with positive selectivity."""

    def test_or_gate_transition(self) -> None:
        """Deterministic: an OR gate with two ON inputs, all combinations."""
        # fmt: off
        tpm = np.array([
            [0, 0.5, 0.5], [0, 0.5, 0.5], [1, 0.5, 0.5], [1, 0.5, 0.5],
            [1, 0.5, 0.5], [1, 0.5, 0.5], [1, 0.5, 0.5], [1, 0.5, 0.5],
        ])
        cm = np.array([[0, 0, 0], [1, 0, 0], [1, 0, 0]])
        # fmt: on
        transition = actual.Transition(
            Substrate(tpm, cm), (0, 1, 1), (1, 0, 0), (0, 1, 2), (0, 1, 2)
        )
        total = 0
        for direction in (Direction.CAUSE, Direction.EFFECT):
            mech_indices = transition.mechanism_indices(direction)
            purv_indices = transition.purview_indices(direction)
            for mechanism in [(mech_indices[0],), mech_indices]:
                for purview in [(purv_indices[0],), purv_indices]:
                    total += _check_ac_iit_sign_agreement(
                        transition, direction, mechanism, purview
                    )
        assert total > 0, "no non-degenerate partitions exercised"

    @settings(max_examples=example_budget(40), deadline=None)
    @given(data=st.data())
    def test_random_substrates(self, data) -> None:
        substrate, before, after = data.draw(binary_transition())
        indices = substrate.unit_indices
        transition = actual.Transition(substrate, before, after, indices, indices)
        direction = data.draw(st.sampled_from([Direction.CAUSE, Direction.EFFECT]))
        mechanism = data.draw(unit_subset(transition.mechanism_indices(direction)))
        purview = data.draw(unit_subset(transition.purview_indices(direction)))
        checked = _check_ac_iit_sign_agreement(transition, direction, mechanism, purview)
        # Vacuity guard: a draw whose partitions were all degenerate checked
        # nothing; skip it so passing examples always exercised the property.
        assume(checked > 0)


def _load_oracle() -> dict:
    return json.loads(_ORACLE_PATH.read_text())


def _iit4_2023_dbi_sia(tpm: list, cm: list, state: tuple[int, ...]):
    """Evaluate the directed bipartitions used by the 2023 reference."""
    substrate = Substrate(np.array(tpm), cm=np.array(cm))
    override = {
        # DIRECTED_BI in the reference corpus means DIRECTED_BIPARTITION.
        "iit": IITConfig(
            version="IIT_4_0_2023",
            mechanism_phi_measure="GENERALIZED_INTRINSIC_DIFFERENCE",
            system_phi_measure="GENERALIZED_INTRINSIC_DIFFERENCE",
            specification_measure="GENERALIZED_INTRINSIC_DIFFERENCE",
            system_partition_scheme="DIRECTED_BIPARTITION",
        ),
        "validate_system_states": False,
    }
    with config.override(**override):
        return System(substrate, tuple(state)).sia()


class TestDirectedBipartitionReference:
    """Compare signed and clamped values to the 2023 corpus at ``b3aaa3e5``.

    The reference records raw integration, including negative values.
    Compare it to ``signed_phi`` and check ``phi`` against the positive
    part (Eqs. 19-20). The same rules apply to normalized scores.
    Allow absolute error of 1e-12 for floating-point reassociation.
    """

    _oracle = _load_oracle()
    _records = _oracle["records"]

    def test_oracle_metadata(self) -> None:
        assert self._oracle["oracle_commit"].startswith("b3aaa3e5")
        assert self._oracle["formalism"] == "IIT_4_0_2023"
        # Guard against an accidentally trivial (all-zero) corpus.
        nonzero = sum(1 for r in self._records if abs(r["phi"]) > _ZERO)
        assert nonzero >= 15, f"expected a nontrivial corpus, got {nonzero} nonzero"

    @pytest.mark.parametrize(
        "record",
        _records,
        ids=[r["name"] for r in _records],
    )
    def test_signed_and_clamped_phi(self, record: dict) -> None:
        sia = _iit4_2023_dbi_sia(record["tpm"], record["cm"], record["state"])

        got_signed = float(sia.signed_phi)
        assert got_signed == pytest.approx(record["phi"], abs=_REFERENCE_ATOL), (
            f"{record['name']}: signed_phi {got_signed!r} != oracle "
            f"{record['phi']!r} (Δ={got_signed - record['phi']:.3e})"
        )
        got_signed_norm = float(sia.signed_normalized_phi)
        assert got_signed_norm == pytest.approx(
            record["normalized_phi"], abs=_REFERENCE_ATOL
        ), (
            f"{record['name']}: signed_normalized_phi {got_signed_norm!r} != "
            f"oracle {record['normalized_phi']!r}"
        )

        got_phi = float(sia.phi)
        assert got_phi == pytest.approx(max(0.0, record["phi"]), abs=_REFERENCE_ATOL), (
            f"{record['name']}: clamped phi {got_phi!r} != max(0, {record['phi']!r})"
        )
        got_norm = float(sia.normalized_phi)
        assert got_norm == pytest.approx(
            max(0.0, record["normalized_phi"]), abs=_REFERENCE_ATOL
        ), (
            f"{record['name']}: clamped normalized_phi {got_norm!r} != "
            f"max(0, {record['normalized_phi']!r})"
        )
