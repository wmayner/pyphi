"""Tests for pyphi.macro.search: bounded intrinsic-unit search (Eqs 16-20)."""

import warnings
from types import SimpleNamespace

import hypothesis.extra.numpy as hnp
import numpy as np
import pytest
from hypothesis import given
from hypothesis import settings
from hypothesis import strategies as st

from pyphi import analyze
from pyphi import config
from pyphi import numerics
from pyphi.conf import ConfigurationError
from pyphi.conf import presets
from pyphi.macro.criteria import Reason
from pyphi.macro.criteria import judge_candidate
from pyphi.macro.criteria import unit_integration
from pyphi.macro.search import ComplexesResult
from pyphi.macro.search import SearchBounds
from pyphi.macro.search import _certified_ceiling
from pyphi.macro.search import _certified_ceiling_modes
from pyphi.macro.search import _compute_ceilings
from pyphi.macro.search import _ii_ceiling
from pyphi.macro.search import _is_micro
from pyphi.macro.search import _resolve_prune
from pyphi.macro.search import _strictly_below
from pyphi.macro.search import _system_micro_indices
from pyphi.macro.search import candidate_mappings
from pyphi.macro.search import competing_systems
from pyphi.macro.search import complexes
from pyphi.macro.search import intrinsic_units
from pyphi.macro.search import is_intrinsic_unit
from pyphi.macro.search import valid_systems
from pyphi.macro.system import MacroSystem
from pyphi.macro.units import MacroUnit
from pyphi.macro.units import blackbox
from pyphi.macro.units import coarse_grain
from pyphi.macro.units import micro_unit
from pyphi.substrate import Substrate
from pyphi.system import System
from pyphi.warnings import PyPhiWarning
from test.conftest import IIT_4_CONFIG
from test.hypothesis_utils import example_budget
from test.macro.test_macro_criteria import bu_substrate
from test.macro.test_macro_criteria import min_substrate
from test.macro.test_macro_tpm import CG_TPM
from test.macro.test_macro_tpm import _asymmetric_substrate


def dancing_couples(w_v):
    """4 units; P(ON next) = 0.05 + 0.05*self + 0.6*horizontal + w_v*vertical.

    Wiring by unit index: 0 -> h=1, v=2; 1 -> h=0, v=3; 2 -> h=3, v=0;
    3 -> h=2, v=1. The authors' Fig 2 scenarios are w_v = 0.0 (sfn),
    0.01 (sfnn), 0.25 (sfs), all in state (0, 0, 0, 0).
    """
    horizontal = {0: 1, 1: 0, 2: 3, 3: 2}
    vertical = {0: 2, 1: 3, 2: 0, 3: 1}
    n = 4
    tpm = np.zeros((2**n, n))
    for row in range(2**n):
        s = tuple((row >> k) & 1 for k in range(n))
        for i in range(n):
            tpm[row, i] = (
                0.05 + 0.05 * s[i] + 0.6 * s[horizontal[i]] + w_v * s[vertical[i]]
            )
    return Substrate(tpm, unit_labels=("A", "B", "C", "D"))


def tie_substrate():
    """3 units, exactly symmetric under swapping A and C.

    B couples to A and C identically; A and C couple to B only. Any
    system on footprint {A, B} has an isomorphic twin on {B, C}
    (overlapping at B), forcing exact phi ties.
    """
    n = 3
    tpm = np.zeros((2**n, n))
    for row in range(2**n):
        s = tuple((row >> k) & 1 for k in range(n))
        tpm[row, 0] = 0.05 + 0.05 * s[0] + 0.6 * s[1]
        tpm[row, 1] = 0.05 + 0.05 * s[1] + 0.3 * s[0] + 0.3 * s[2]
        tpm[row, 2] = 0.05 + 0.05 * s[2] + 0.6 * s[1]
    return Substrate(tpm, unit_labels=("A", "B", "C"))


SF_STATE = (0, 0, 0, 0)
AC = MacroUnit((0, 2), 1, coarse_grain(2, on_counts={2}))
AB = MacroUnit((0, 1), 1, coarse_grain(2, on_counts={2}))


class TestSearchBounds:
    def test_defaults(self):
        bounds = SearchBounds()
        assert bounds.max_constituents == 4
        assert bounds.max_update_grain == 1
        assert bounds.max_depth == 1
        assert bounds.mappings == "FAMILIES"
        assert bounds.exhaustive_cap == 8
        assert bounds.apportionment == "NONE"
        assert bounds.max_background == 0

    def test_frozen(self):
        bounds = SearchBounds()
        with pytest.raises(AttributeError):
            bounds.max_depth = 2

    def test_max_micro_grain_composes(self):
        assert SearchBounds().max_micro_grain == 1
        assert SearchBounds(max_update_grain=2, max_depth=2).max_micro_grain == 4

    def test_max_constituents_below_one_rejected(self):
        with pytest.raises(ValueError, match="max_constituents"):
            SearchBounds(max_constituents=0)

    def test_max_update_grain_below_one_rejected(self):
        with pytest.raises(ValueError, match="max_update_grain"):
            SearchBounds(max_update_grain=0)

    def test_negative_max_depth_rejected(self):
        with pytest.raises(ValueError, match="max_depth"):
            SearchBounds(max_depth=-1)

    def test_unknown_mappings_policy_rejected(self):
        with pytest.raises(ValueError, match="mappings"):
            SearchBounds(mappings="ALL")

    def test_unknown_apportionment_policy_rejected(self):
        with pytest.raises(ValueError, match="apportionment"):
            SearchBounds(apportionment="ALWAYS")

    @pytest.mark.parametrize("value", [2.0, True, "2"])
    def test_non_integer_bounds_rejected(self, value):
        with pytest.raises(TypeError, match="max_update_grain must be an integer"):
            SearchBounds(max_update_grain=value)

    def test_numpy_integer_bounds_accepted(self):
        bounds = SearchBounds(max_update_grain=np.int64(2))
        assert type(bounds.max_update_grain) is int

    def test_enumerate_requires_max_background(self):
        with pytest.raises(ValueError, match="max_background"):
            SearchBounds(apportionment="ENUMERATE")
        assert (
            SearchBounds(apportionment="ENUMERATE", max_background=1).max_background == 1
        )


class TestCandidateMappings:
    def test_families_two_constituents_grain_one(self):
        tables = candidate_mappings(2, 1, SearchBounds())
        # Coarse-grainings (canonicalized: complement when the all-OFF
        # state maps to ON), then black-boxings, first-seen order:
        # on_counts {0} -> complement of (1,0,0,0) = at-least-one-ON;
        # {1} -> exactly-one-ON; {2} -> both-ON; {0,1}, {0,2}, {1,2} ->
        # duplicates of the first three; blackbox {0} -> constituent-0;
        # {1} -> constituent-1; {0,1} -> duplicate of both-ON.
        assert tables == (
            (0, 1, 1, 1),
            (0, 1, 1, 0),
            (0, 0, 0, 1),
            (0, 1, 0, 1),
            (0, 0, 1, 1),
        )

    def test_families_count_three_constituents(self):
        assert len(candidate_mappings(3, 1, SearchBounds())) == 13

    def test_families_higher_grain_blackbox_only(self):
        # Coarse-graining is defined at update grain 1 only.
        tables = candidate_mappings(1, 2, SearchBounds(max_update_grain=2))
        assert tables == ((0, 0, 1, 1),)

    def test_exhaustive_min_shape(self):
        tables = candidate_mappings(2, 1, SearchBounds(mappings="EXHAUSTIVE"))
        # 2**(4-1) - 1 = 7 canonical surjective tables.
        assert len(tables) == 7
        assert len(set(tables)) == 7
        for table in tables:
            assert table[0] == 0  # canonical: all-OFF maps to OFF
            assert 1 in table  # surjective
        assert (0, 0, 0, 1) in tables

    def test_exhaustive_numpy_dimensions(self):
        bounds = SearchBounds(mappings="EXHAUSTIVE")
        assert len(candidate_mappings(np.int8(3), 1, bounds)) == 127
        with pytest.raises(ValueError, match="exhaustive_cap"):
            candidate_mappings(1, np.uint8(8), bounds)

    def test_exhaustive_cap_exceeded(self):
        with pytest.raises(ValueError, match="exhaustive_cap"):
            candidate_mappings(
                2,
                2,
                SearchBounds(mappings="EXHAUSTIVE", max_update_grain=2),
            )

    def test_all_tables_canonical_and_unique(self):
        for policy in ("FAMILIES", "EXHAUSTIVE"):
            tables = candidate_mappings(2, 1, SearchBounds(mappings=policy))
            assert len(set(tables)) == len(tables)
            assert all(t[0] == 0 for t in tables)


class TestFig2Verdicts:
    """Battery 1: the three dancing-couples scenarios (authors'
    committed values, asserted at 1e-13)."""

    def test_sfn_not_integrated(self):
        with config.override(**presets.iit4_2023):
            verdict = is_intrinsic_unit(dancing_couples(0.0), AC, SF_STATE)
        assert not verdict.valid
        assert verdict.reason is Reason.NOT_INTEGRATED
        assert verdict.phi == pytest.approx(0.0, abs=1e-13)

    def test_sfn_singleton_anchor(self):
        with config.override(**presets.iit4_2023):
            phi = unit_integration(dancing_couples(0.0), (0,), (SF_STATE,))
        assert phi == pytest.approx(0.02363345634846179, abs=1e-13)

    def test_sfnn_not_maximal(self):
        with config.override(**presets.iit4_2023):
            verdict = is_intrinsic_unit(dancing_couples(0.01), AC, SF_STATE)
        assert not verdict.valid
        assert verdict.reason is Reason.NOT_MAXIMAL
        assert verdict.phi == pytest.approx(0.004863714555961354, abs=1e-13)
        assert verdict.witness is not None
        assert len(verdict.witness.macro_units) == 1
        assert verdict.witness_phi == pytest.approx(0.023640988356789627, abs=1e-13)
        assert verdict.num_competitors == 2

    def test_sfs_valid(self):
        with config.override(**presets.iit4_2023):
            verdict = is_intrinsic_unit(dancing_couples(0.25), AC, SF_STATE)
        assert verdict.valid
        assert verdict.reason is Reason.VALID
        assert verdict.phi == pytest.approx(0.16758555077361778, abs=1e-13)
        assert verdict.witness is None
        assert verdict.num_competitors == 2

    def test_sfs_horizontal_pair_valid(self):
        with config.override(**presets.iit4_2023):
            verdict = is_intrinsic_unit(dancing_couples(0.25), AB, SF_STATE)
        assert verdict.valid
        assert verdict.phi == pytest.approx(0.6728123807299448, abs=1e-13)


class TestMicroExemption:
    def test_micro_unit_trivially_valid(self):
        with config.override(**presets.iit4_2023):
            verdict = is_intrinsic_unit(min_substrate(), micro_unit(0), (0, 0))
        assert verdict.valid
        assert verdict.reason is Reason.VALID
        # min singletons have phi_s = 0, yet micro units are valid ground.
        assert verdict.phi == 0.0
        assert verdict.num_competitors == 0

    def test_reducible_micro_unit_still_valid(self):
        with config.override(**presets.iit4_2023):
            verdict = is_intrinsic_unit(bu_substrate(), micro_unit(2), (0, 0, 0))
        assert verdict.valid
        assert verdict.phi == 0.0


class TestGrainRaisedSingleton:
    def test_no_competitors_and_gated_by_integration(self):
        # Macroing over updates (Fig 3D): a singleton footprint admits
        # no proper-subset competitors, so the verdict reduces to Eq 16.
        unit = MacroUnit((0,), 2, blackbox(1, 2, (0,)))
        bounds = SearchBounds(max_update_grain=2)
        history = ((1, 0, 1, 0), (1, 0, 1, 0))
        with config.override(**presets.iit4_2023):
            verdict = is_intrinsic_unit(
                _asymmetric_substrate(), unit, history, bounds=bounds
            )
        assert verdict.num_competitors == 0
        assert verdict.valid == numerics.is_positive(verdict.phi)
        assert verdict.reason in (Reason.VALID, Reason.NOT_INTEGRATED)


@pytest.mark.parametrize(
    "as_numpy",
    [np.array, lambda h: [np.array(s) for s in h]],
    ids=["2-D array", "list of arrays"],
)
def test_a_numpy_history_is_a_history(as_numpy):
    unit = MacroUnit((0,), 2, blackbox(1, 2, (0,)))
    bounds = SearchBounds(max_update_grain=2)
    history = ((1, 0, 1, 0), (1, 0, 1, 0))
    with config.override(**presets.iit4_2023):
        expected = is_intrinsic_unit(
            _asymmetric_substrate(), unit, history, bounds=bounds
        )
        got = is_intrinsic_unit(
            _asymmetric_substrate(), unit, as_numpy(history), bounds=bounds
        )
    assert (got.valid, got.phi, got.reason) == (
        expected.valid,
        expected.phi,
        expected.reason,
    )


class TestCompetingSystems:
    def test_sfs_competitors_are_the_singletons(self):
        with config.override(**presets.iit4_2023):
            systems = competing_systems(dancing_couples(0.25), AC, SF_STATE)
        assert len(systems) == 2
        footprints = {
            tuple(u.micro_constituents for u in s.macro_units) for s in systems
        }
        assert footprints == {((0,),), ((2,),)}

    def test_own_constituent_system_excluded(self):
        with config.override(**presets.iit4_2023):
            systems = competing_systems(dancing_couples(0.25), AC, SF_STATE)
        own = (micro_unit(0), micro_unit(2))
        assert all(s.macro_units != own for s in systems)

    def test_micro_unit_has_no_competitors(self):
        with config.override(**presets.iit4_2023):
            assert competing_systems(min_substrate(), micro_unit(0), (0, 0)) == ()

    def test_all_member_footprints_proper_subsets(self):
        unit = MacroUnit((0, 1, 2), 1, coarse_grain(3, on_counts={3}))
        with config.override(**presets.iit4_2023):
            systems = competing_systems(bu_substrate(), unit, (0, 0, 0))
        footprint = set(unit.micro_constituents)
        for system in systems:
            for member in system.macro_units:
                assert set(member.micro_constituents) < footprint


MIN_BOTH_ON = MacroUnit((0, 1), 1, coarse_grain(2, on_counts={2}))


def _spans_footprint(system, footprint):
    """True if ``system`` is a single unit covering all of ``footprint``."""
    return len(system.macro_units) == 1 and set(
        system.macro_units[0].micro_constituents
    ) == set(footprint)


class TestWrappingExcludedFromF:
    """Eq 17's competition excludes v^J, the candidate itself.

    Marshall (clarification): the subset condition in f(U^J, W^J) is on
    the total constituents and is not strict, and the comparison is over
    v' != v^J. A single unit spanning all of U^J is the candidate's own
    grain, so it never competes; admitting it would force the candidate
    to beat its own inflated macro phi_s, which the ``min`` example
    refutes. See ``experiment_marshall_f.py``.
    """

    def test_wrapping_never_in_competitors_depth_one(self):
        with config.override(**presets.iit4_2023):
            systems = competing_systems(min_substrate(), MIN_BOTH_ON, (0, 0))
        assert all(not _spans_footprint(s, (0, 1)) for s in systems)

    def test_min_unit_valid_despite_higher_wrapping_phi(self):
        # Constituent-system phi_s is tiny (0.005); the one-unit wrapping
        # is large (0.788). The unit is still VALID because the wrapping
        # is excluded from f.
        with config.override(**presets.iit4_2023):
            verdict = is_intrinsic_unit(min_substrate(), MIN_BOTH_ON, (0, 0))
            wrapping_phi = float(
                MacroSystem.from_micro(min_substrate(), (MIN_BOTH_ON,), ((0, 0),))
                .sia()
                .phi
            )
        assert verdict.valid
        assert verdict.reason is Reason.VALID
        assert verdict.phi == pytest.approx(0.005106576483955726, abs=1e-13)
        assert wrapping_phi == pytest.approx(0.7883339770634886, abs=1e-12)
        assert wrapping_phi > verdict.phi

    def test_admitting_wrapping_would_flip_min_verdict(self):
        # The control: were the wrapping admitted (the naive-literal
        # reading), min's macro unit would fail Eq 17. This is why the
        # exclusion is load-bearing, not a free choice.
        with config.override(**presets.iit4_2023):
            shipped = competing_systems(min_substrate(), MIN_BOTH_ON, (0, 0))
            phi_vJ = float(
                unit_integration(min_substrate(), MIN_BOTH_ON.constituents, (0, 0))
            )
            wrapping = MacroSystem.from_micro(min_substrate(), (MIN_BOTH_ON,), ((0, 0),))
            competitors = [(s, float(s.sia().phi)) for s in shipped]
            with_wrapping = judge_candidate(
                phi_vJ, [*competitors, (wrapping, float(wrapping.sia().phi))]
            )
            without_wrapping = judge_candidate(phi_vJ, competitors)
        assert without_wrapping.reason is Reason.VALID
        assert with_wrapping.reason is Reason.NOT_MAXIMAL

    def test_same_union_meso_reorganizations_compete_depth_two(self):
        # At depth 2, f for a candidate over the whole footprint includes
        # same-U^J reorganizations into several smaller units, and still
        # excludes any single unit spanning U^J.
        unit = MacroUnit((0, 1, 2), 1, coarse_grain(3, on_counts={3}))
        bounds = SearchBounds(max_depth=2, max_constituents=3)
        with config.override(**presets.iit4_2023):
            systems = competing_systems(
                dancing_couples(0.25), unit, SF_STATE, bounds=bounds
            )
        footprint = (0, 1, 2)
        same_union_multi = [
            s
            for s in systems
            if len(s.macro_units) > 1
            and {i for u in s.macro_units for i in u.micro_constituents}
            == set(footprint)
        ]
        assert same_union_multi
        assert all(not _spans_footprint(s, footprint) for s in systems)


class TestVerdictMappingIndependence:
    """Battery 4: Eq 16 mapping-independence -- mapped variants of one
    decomposition at one update grain share the verdict."""

    def test_variants_share_verdict(self):
        variant_a = MacroUnit((0, 2), 1, coarse_grain(2, on_counts={1, 2}))
        variant_b = MacroUnit((0, 2), 1, blackbox(2, 1, (0,)))
        with config.override(**presets.iit4_2023):
            substrate = dancing_couples(0.25)
            verdicts = [
                is_intrinsic_unit(substrate, unit, SF_STATE)
                for unit in (AC, variant_a, variant_b)
            ]
        for verdict in verdicts[1:]:
            assert verdict.valid == verdicts[0].valid
            assert verdict.reason is verdicts[0].reason
            assert verdict.phi == verdicts[0].phi
            assert verdict.num_competitors == verdicts[0].num_competitors


class TestIntrinsicUnits:
    def test_min_pool_and_verdicts(self):
        with config.override(**presets.iit4_2023):
            result = intrinsic_units(min_substrate(), (0, 0), bounds=SearchBounds())
        # 2 micro units + 5 canonical FAMILIES variants of (0, 1).
        assert len(result.units) == 7
        grouped = result.units_by_footprint()
        assert set(grouped) == {(0,), (1,), (0, 1)}
        assert {u.mapping for u in grouped[(0, 1)]} == set(
            candidate_mappings(2, 1, SearchBounds())
        )
        assert all(u.constituents == (0, 1) for u in grouped[(0, 1)])
        # One verdict per decomposition (not per variant): 2 micro + 1.
        assert len(result.verdicts) == 3
        pair = [v for v in result.verdicts if v.constituents == (0, 1)]
        assert len(pair) == 1
        assert pair[0].verdict.valid
        assert pair[0].verdict.phi == pytest.approx(0.005106576483955726, abs=1e-13)
        assert pair[0].verdict.num_competitors == 2

    def test_micro_units_axiomatically_valid(self):
        with config.override(**presets.iit4_2023):
            result = intrinsic_units(min_substrate(), (0, 0), bounds=SearchBounds())
        micro = [v for v in result.verdicts if len(v.constituents) == 1]
        assert len(micro) == 2
        for verdict in micro:
            assert verdict.verdict.valid
            assert verdict.verdict.phi == 0.0  # valid despite zero phi

    def test_tie_substrate_excludes_unintegrated_footprint(self):
        bounds = SearchBounds(max_constituents=2)
        with config.override(**presets.iit4_2023):
            result = intrinsic_units(tie_substrate(), (0, 0, 0), bounds=bounds)
        grouped = result.units_by_footprint()
        # (0, 2) is causally disconnected: NOT_INTEGRATED, no variants.
        assert (0, 2) not in grouped
        assert set(grouped) == {(0,), (1,), (2,), (0, 1), (1, 2)}
        assert len(result.units) == 3 + 5 + 5
        rejected = [v for v in result.verdicts if v.constituents == (0, 2)]
        assert len(rejected) == 1
        assert rejected[0].verdict.reason is Reason.NOT_INTEGRATED

    def test_bu_micro_only_pool(self):
        with config.override(**presets.iit4_2023):
            result = intrinsic_units(bu_substrate(), (0, 0, 0), bounds=SearchBounds())
        # Pairs are unintegrated; ABC is beaten by the singleton {A}
        # system at phi 1.0; pool stays micro.
        assert len(result.units) == 3
        full = [v for v in result.verdicts if v.constituents == (0, 1, 2)]
        assert len(full) == 1
        assert full[0].verdict.reason is Reason.NOT_MAXIMAL
        assert full[0].verdict.phi == pytest.approx(0.8300749985576875, abs=1e-13)
        assert full[0].verdict.witness_phi == 1.0
        # Unit C: reducible (phi 0), still valid ground.
        unit_c = [v for v in result.verdicts if v.constituents == (2,)]
        assert unit_c[0].verdict.valid
        assert unit_c[0].verdict.phi == 0.0

    def test_history_length_validated(self):
        with pytest.raises(ValueError, match="at least 1 entries"):
            intrinsic_units(min_substrate(), (), bounds=SearchBounds())
        with pytest.raises(ValueError, match="bare state"):
            intrinsic_units(
                min_substrate(), (0, 0), bounds=SearchBounds(max_update_grain=2)
            )

    def test_result_is_frozen(self):
        with config.override(**presets.iit4_2023):
            result = intrinsic_units(min_substrate(), (0, 0), bounds=SearchBounds())
        with pytest.raises(AttributeError):
            result.units = ()


def assert_eq18(system):
    """Eq 19: stakes (footprint union apportionment) pairwise disjoint."""
    claimed = set()
    for unit in system.macro_units:
        stake = set(unit.micro_constituents) | set(unit.background_apportionment)
        assert not (claimed & stake)
        claimed |= stake


class TestValidSystems:
    def test_min_count_and_eq18(self):
        with config.override(**presets.iit4_2023):
            systems = valid_systems(min_substrate(), (0, 0), bounds=SearchBounds())
        # {A}, {B}, {A,B} plus the 5 one-unit mapped variants.
        assert len(systems) == 8
        for system in systems:
            assert_eq18(system)

    def test_bu_keeps_singleton_reached_through_the_background(self):
        # {C} = 0 has no predecessor with (A, B) held at (0, 0), but the
        # universe state (0, 1, 0) produces it, so its cause TPM reaches it
        # and the system is constructed like the other 6 micro combinations.
        with config.override(**presets.iit4_2023):
            systems = valid_systems(bu_substrate(), (0, 0, 0), bounds=SearchBounds())
        assert len(systems) == 7
        assert any(
            tuple(u.micro_constituents for u in s.macro_units) == ((2,),)
            for s in systems
        )

    def test_tie_substrate_count(self):
        bounds = SearchBounds(max_constituents=2)
        with config.override(**presets.iit4_2023):
            systems = valid_systems(tie_substrate(), (0, 0, 0), bounds=bounds)
        # 7 micro combos + 5 [alpha_AB] + 5 [alpha_AB, C] + 5 [alpha_BC]
        # + 5 [alpha_BC, A].
        assert len(systems) == 27
        for system in systems:
            assert_eq18(system)


class TestMinDriver:
    """Battery 2: min end-to-end with EXHAUSTIVE mappings (7 canonical
    tables after complement dedup)."""

    def test_macro_complex_found(self):
        bounds = SearchBounds(mappings="EXHAUSTIVE")
        with config.override(**presets.iit4_2023):
            result = complexes(min_substrate(), (0, 0), bounds=bounds)
        assert len(result.complexes) == 1
        winner = result.complexes[0]
        # The argmax mapping is the authors' both-on coarse-graining,
        # in canonical form. Golden recorded at implementation time;
        # sanity: equals the committed both-on macro phi
        # (0.7883339770634886) at 1e-13.
        assert winner.macro_units == (MacroUnit((0, 1), 1, (0, 0, 0, 1)),)
        assert float(winner.phi) == pytest.approx(0.7883339770634884, abs=1e-13)
        assert result.ties == ()

    def test_records_contain_micro_pair_anchor(self):
        bounds = SearchBounds(mappings="EXHAUSTIVE")
        with config.override(**presets.iit4_2023):
            result = complexes(min_substrate(), (0, 0), bounds=bounds)
        by_units = {r.system.macro_units: r.phi for r in result.records}
        assert by_units[(micro_unit(0), micro_unit(1))] == pytest.approx(
            0.005106576483955726, abs=1e-13
        )

    def test_records_match_independent_recomputation(self):
        # Battery 4: memoized phi equals a fresh evaluation.
        bounds = SearchBounds(mappings="EXHAUSTIVE")
        with config.override(**presets.iit4_2023):
            result = complexes(min_substrate(), (0, 0), bounds=bounds)
            for record in result.records[:3]:
                fresh = MacroSystem.from_micro(
                    record.system.micro_substrate,
                    record.system.macro_units,
                    record.system.micro_history,
                )
                assert fresh.sia().phi == pytest.approx(record.phi, abs=1e-13)

    def test_every_record_satisfies_eq18(self):
        bounds = SearchBounds(mappings="EXHAUSTIVE")
        with config.override(**presets.iit4_2023):
            result = complexes(min_substrate(), (0, 0), bounds=bounds)
        for record in result.records:
            assert_eq18(record.system)

    @pytest.mark.parametrize("prune", ["off", "certified"])
    def test_excluded_records_and_margin_cover_same_footprint_rivals(self, prune):
        bounds = SearchBounds(mappings="EXHAUSTIVE")
        with config.override(**presets.iit4_2023):
            result = complexes(min_substrate(), (0, 0), bounds=bounds, prune=prune)
        winner = result.complexes[0]
        # The seven losing candidates on the winner's own footprint
        # {0,1}: six rival mappings and the micro pair. The two
        # singletons have φ_s = 0, so they are reducible and not rivals.
        assert len(winner.excluded) == 7
        if prune == "off":
            assert all(not e.gated and e.phi > 0 for e in winner.excluded)
        else:
            assert any(e.gated for e in winner.excluded)
            assert all(
                (e.phi is None and e.ii_ceiling > 0) if e.gated else (e.phi > 0)
                for e in winner.excluded
            )
        assert any(
            e.unit_indices == (0, 1)
            and e.macro_units == (micro_unit(0), micro_unit(1))
            and e.phi == pytest.approx(0.005106576483955726, abs=1e-13)
            for e in winner.excluded
        )
        # The winning grain beat its best overlapping rival (the
        # (0,1,0,1)/(0,0,1,1) mappings, phi 0.2532971079071088) by:
        assert winner.exclusion_margin == pytest.approx(0.5350368691563798, abs=1e-13)
        assert winner.effectively_tied is False


class TestBuDriver:
    """Battery 3: micro-exemption under the consistent convention (see
    bu_substrate's docstring). The full micro system is admissible and
    reproduces the committed phi, but the singleton systems {A} and {B}
    (phi 1.0) beat it, so they are the complexes -- golden recorded at
    implementation time."""

    def test_micro_system_admissible_and_anchored(self):
        with config.override(**presets.iit4_2023):
            result = complexes(bu_substrate(), (0, 0, 0), bounds=SearchBounds())
        by_units = {r.system.macro_units: r.phi for r in result.records}
        full = tuple(micro_unit(i) for i in range(3))
        assert by_units[full] == pytest.approx(0.8300749985576875, abs=1e-13)

    def test_complexes_are_the_strong_singletons(self):
        with config.override(**presets.iit4_2023):
            result = complexes(bu_substrate(), (0, 0, 0), bounds=SearchBounds())
        footprints = {
            tuple(u.micro_constituents for u in s.macro_units) for s in result.complexes
        }
        assert footprints == {((0,),), ((1,),)}
        assert all(
            float(s.phi) == pytest.approx(1.0, abs=1e-13) for s in result.complexes
        )
        assert result.ties == ()

    def test_depth_zero_complex_is_the_micro_pair(self):
        # max_depth=0 restricts P(u) to micro systems; the singletons
        # are reducible (phi 0), so the micro pair (phi 0.0051) is the
        # only complex at depth 0.
        bounds = SearchBounds(max_depth=0)
        with config.override(**presets.iit4_2023):
            result = complexes(min_substrate(), (0, 0), bounds=bounds)
        assert isinstance(result, ComplexesResult)
        assert len(result.complexes) == 1


class TestTiePath:
    """Battery 5: the exactly-symmetric fixture. Every system on
    footprint {A,B} has a permutation-identical twin on {B,C}, so every
    asymmetric-footprint clique ties at phi (and at big Phi under
    Composition escalation, at precision) and fails exclusion. The
    recursive walk continues past each failed clique -- their units stay
    available -- and condenses onto the substrate's own symmetric
    candidate: the three-singleton system, the only competitive
    candidate that is its own mirror image."""

    def test_tied_twins_fail_and_symmetric_complex_is_accepted(self):
        bounds = SearchBounds(max_constituents=2)
        with config.override(**presets.iit4_2023):
            result = complexes(tie_substrate(), (0, 0, 0), bounds=bounds)
        # The top clique is the (0,1,1,1)-mapped mirror pair.
        top = result.ties[0]
        assert {tuple(u.micro_constituents for u in s.macro_units) for s in top} == {
            ((0, 1),),
            ((1, 2),),
        }
        assert all(s.macro_units[0].mapping == (0, 1, 1, 1) for s in top)
        phis = {r.system: r.phi for r in result.records}
        a, b = top
        assert numerics.eq(phis[a], phis[b])
        assert phis[a] == pytest.approx(0.3881829280978132, abs=1e-13)
        # The accepted complex is the symmetric three-singleton system.
        assert len(result.complexes) == 1
        winner = result.complexes[0]
        assert winner.unit_indices == (0, 1, 2)
        assert tuple(u.micro_constituents for u in winner.macro_units) == (
            (0,),
            (1,),
            (2,),
        )
        assert float(winner.phi) == pytest.approx(0.08449862433339383, abs=1e-13)


class TestCostGuard:
    """Battery 6: the full default-bounds driver on the cg substrate
    terminates and its record reproduces the reference micro panel."""

    def test_default_driver_on_cg(self):
        with config.override(**presets.iit4_2023):
            substrate = Substrate(CG_TPM, unit_labels=("A", "B", "C", "D"))
            result = complexes(substrate, (0, 0, 0, 0))
        by_units = {r.system.macro_units: r.phi for r in result.records}
        panel = {
            (micro_unit(0),): 0.003976279885291341,
            (micro_unit(0), micro_unit(1)): 0.044088890564147803,
            tuple(micro_unit(i) for i in range(4)): 0.02015654077792439,
        }
        for units, expected in panel.items():
            assert by_units[units] == pytest.approx(expected, abs=1e-13)
        for record in result.records:
            assert_eq18(record.system)
        # Driver-outcome golden, recorded at implementation time: the
        # search recovers the paper's Example 2 macro system -- both-on
        # coarse-grainings over (A, B) and (C, D) -- as the unique
        # complex, with the reference φ from the exact construction.
        assert len(result.complexes) == 1
        winner = result.complexes[0]
        assert winner.macro_units == (
            MacroUnit((0, 1), 1, (0, 0, 0, 1)),
            MacroUnit((2, 3), 1, (0, 0, 0, 1)),
        )
        phis = {r.system.macro_units: r.phi for r in result.records}
        assert phis[winner.macro_units] == pytest.approx(1.0040208141253277, abs=1e-13)
        assert result.ties == ()


def test_public_surface_importable():
    from pyphi import macro

    for name in (
        "SearchBounds",
        "complexes",
        "intrinsic_units",
        "is_intrinsic_unit",
        "judge_candidate",
        "unit_integration",
        "valid_systems",
    ):
        assert hasattr(macro, name)


class TestMacroParallelConfig:
    def test_option_exists_with_family_defaults(self):
        from collections.abc import Mapping

        from pyphi import config

        option = config.infrastructure.parallel_macro_system_evaluation
        assert isinstance(option, Mapping)
        assert option["parallel"] is True
        assert option["sequential_threshold"] == 2**4
        assert option["chunksize"] == 2**6

    def test_global_switch_gates_the_option(self):
        # With the global switch off, the option's own parallel flag is
        # forced off (an explicit per-call override still wins, matching
        # the rest of the parallel-option family).
        from pyphi import conf
        from pyphi import config

        enabled = {
            "parallel": True,
            "sequential_threshold": 1,
            "chunksize": 1,
            "progress": False,
        }
        with config.override(parallel=False):
            gated = conf.parallel_kwargs(enabled)
            overridden = conf.parallel_kwargs(enabled, parallel=True)
        assert gated["parallel"] is False
        assert overridden["parallel"] is True


class TestEvaluateSystems:
    """The shared batch-evaluation helper that drives parallelism."""

    def _min_systems(self):
        sub = min_substrate()
        state = (0, 0)
        tables = [(0, 0, 0, 1), (0, 1, 1, 1), (0, 1, 1, 0)]
        return [
            MacroSystem.from_micro(sub, (MacroUnit((0, 1), 1, t),), (state,))
            for t in tables
        ]

    def test_in_process_matches_direct_sia_and_order(self):
        from pyphi.macro.search import _evaluate_systems

        systems = self._min_systems()
        with config.override(**presets.iit4_2023):
            reference = [s.sia().phi for s in systems]
            memo = {}
            _evaluate_systems(systems, memo, None)
        assert [memo[s] for s in systems] == reference

    def test_dedups_against_memo_and_within_batch(self):
        from pyphi.macro.search import _evaluate_systems

        systems = self._min_systems()
        with config.override(**presets.iit4_2023):
            memo = {systems[0]: 123.0}  # sentinel: must not recompute
            _evaluate_systems([systems[0], systems[1], systems[1]], memo, None)
        assert memo[systems[0]] == 123.0  # untouched
        assert systems[1] in memo

    def test_empty_input_is_noop(self):
        from pyphi.macro.search import _evaluate_systems

        memo = {}
        _evaluate_systems([], memo, None)
        _evaluate_systems([None, None], memo, None)
        assert memo == {}

    def test_parallel_path_matches_sequential(self):
        from pyphi.macro.search import _evaluate_systems

        systems = self._min_systems()
        enabled = {"parallel": True, "sequential_threshold": 1, "chunksize": 1}
        with config.override(**presets.iit4_2023):
            reference = [s.sia().phi for s in systems]
            memo = {}
            with config.override(parallel=True):
                _evaluate_systems(systems, memo, enabled)
        assert [memo[s] for s in systems] == reference

    def test_thread_backend_matches_sequential_and_restores_config(self):
        """On the thread backend, workers share the parent's live config, so
        the sequential-inner-sia override must be a single parent-side scope
        (concurrent per-worker override enter/exit pairs interleave on the
        shared global and can leave it corrupted after the dispatch).
        """
        from pyphi.macro.search import _evaluate_systems

        systems = self._min_systems()
        enabled = {"parallel": True, "sequential_threshold": 1, "chunksize": 1}
        with config.override(**presets.iit4_2023):
            reference = [s.sia().phi for s in systems]
            memo = {}
            with config.override(parallel=True, parallel_backend="thread"):
                _evaluate_systems(systems, memo, enabled)
                assert config.infrastructure.parallel is True
        assert [memo[s] for s in systems] == reference


def _results_equal(a, b):
    """Field-identical ComplexesResult, including record order,
    bitwise phi, and gating metadata."""
    assert a.complexes == b.complexes
    assert a.ties == b.ties
    assert [r.system for r in a.records] == [r.system for r in b.records]
    assert [None if r.phi is None else float(r.phi) for r in a.records] == [
        None if r.phi is None else float(r.phi) for r in b.records
    ]
    assert [(r.gated, r.ii_ceiling) for r in a.records] == [
        (r.gated, r.ii_ceiling) for r in b.records
    ]


class TestParallelEquivalenceSweep:
    """The P(u) sweep under the macro parallel option reproduces the
    sequential ComplexesResult exactly."""

    def test_min_exhaustive_driver(self):
        bounds = SearchBounds(mappings="EXHAUSTIVE")
        enabled = {"parallel": True, "sequential_threshold": 1, "chunksize": 1}
        with config.override(**presets.iit4_2023):
            sequential = complexes(min_substrate(), (0, 0), bounds=bounds)
            with config.override(
                parallel=True, parallel_macro_system_evaluation=enabled
            ):
                parallel = complexes(min_substrate(), (0, 0), bounds=bounds)
        _results_equal(sequential, parallel)

    def test_tie_path_driver(self):
        bounds = SearchBounds(max_constituents=2)
        enabled = {"parallel": True, "sequential_threshold": 1, "chunksize": 1}
        with config.override(**presets.iit4_2023):
            sequential = complexes(tie_substrate(), (0, 0, 0), bounds=bounds)
            with config.override(
                parallel=True, parallel_macro_system_evaluation=enabled
            ):
                parallel = complexes(tie_substrate(), (0, 0, 0), bounds=bounds)
        _results_equal(sequential, parallel)
        assert len(parallel.complexes) == 1
        assert parallel.complexes[0].unit_indices == (0, 1, 2)
        assert len(parallel.ties) == 6


class TestParallelEquivalenceRecursion:
    """A full default-bounds driver run (where the recursion does real
    work) under the parallel option reproduces the sequential result."""

    def test_dancing_couples_driver(self):
        enabled = {"parallel": True, "sequential_threshold": 1, "chunksize": 1}
        with config.override(**presets.iit4_2023):
            sequential = complexes(dancing_couples(0.25), SF_STATE)
            with config.override(
                parallel=True, parallel_macro_system_evaluation=enabled
            ):
                parallel = complexes(dancing_couples(0.25), SF_STATE)
        _results_equal(sequential, parallel)

    def test_intrinsic_units_pool_identical(self):
        enabled = {"parallel": True, "sequential_threshold": 1, "chunksize": 1}
        with config.override(**presets.iit4_2023):
            seq = intrinsic_units(dancing_couples(0.25), SF_STATE, bounds=SearchBounds())
            with config.override(
                parallel=True, parallel_macro_system_evaluation=enabled
            ):
                par = intrinsic_units(
                    dancing_couples(0.25),
                    SF_STATE,
                    bounds=SearchBounds(),
                )
        assert seq.units == par.units
        assert [v.constituents for v in seq.verdicts] == [
            v.constituents for v in par.verdicts
        ]
        assert [v.verdict.phi for v in seq.verdicts] == [
            v.verdict.phi for v in par.verdicts
        ]


class TestParallelGating:
    def test_default_config_runs_in_process(self, monkeypatch):
        # With the global switch off (the default), the driver must not
        # dispatch to a process pool: map_reduce is never called
        # (it is imported lazily from pyphi.parallel inside the helper).
        import pyphi.parallel

        def _boom(*args, **kwargs):
            raise AssertionError("map_reduce should not run under global parallel=False")

        monkeypatch.setattr(pyphi.parallel, "map_reduce", _boom)
        with config.override(**presets.iit4_2023):
            result = complexes(
                min_substrate(), (0, 0), bounds=SearchBounds(mappings="EXHAUSTIVE")
            )
        assert len(result.complexes) == 1


class TestParallelCostGuard:
    """The default-bounds cg driver under the parallel option matches
    the sequential reference exactly."""

    def test_cg_driver_parallel_matches_golden(self):
        enabled = {"parallel": True, "sequential_threshold": 1}
        with config.override(**presets.iit4_2023):
            substrate = Substrate(CG_TPM, unit_labels=("A", "B", "C", "D"))
            sequential = complexes(substrate, (0, 0, 0, 0))
            with config.override(
                parallel=True, parallel_macro_system_evaluation=enabled
            ):
                parallel = complexes(substrate, (0, 0, 0, 0))
        _results_equal(sequential, parallel)
        assert len(parallel.complexes) == 1
        winner = parallel.complexes[0]
        assert winner.macro_units == (
            MacroUnit((0, 1), 1, (0, 0, 0, 1)),
            MacroUnit((2, 3), 1, (0, 0, 0, 1)),
        )
        phis = {r.system.macro_units: r.phi for r in parallel.records}
        assert phis[winner.macro_units] == pytest.approx(1.0040208141253277, abs=1e-13)


def decaying_chain_substrate():
    """4 units, reciprocal couplings 0.6 (0-1), 0.3 (1-2), 0.15 (2-3).

    The phi landscape is a chain: {A,B} > {B,C} > {C,D} with {B,C}
    overlapping both. Recursive condensation yields {A,B} and {C,D};
    a non-recursive local-maximum predicate would orphan {C,D}.
    """
    n = 4
    weights = np.zeros((n, n))
    weights[0, 1] = weights[1, 0] = 0.6
    weights[1, 2] = weights[2, 1] = 0.3
    weights[2, 3] = weights[3, 2] = 0.15
    for i in range(n):
        weights[i, i] = 0.05
    tpm = np.zeros((2**n, n))
    for row in range(2**n):
        s = np.array([(row >> k) & 1 for k in range(n)])
        tpm[row] = 0.05 + weights @ s
    return Substrate(tpm, unit_labels=("A", "B", "C", "D"))


class TestRecursiveCondensation:
    def test_chain_yields_both_disjoint_complexes(self):
        substrate = decaying_chain_substrate()
        with config.override(**presets.iit4_2023):
            result = complexes(substrate, (0, 0, 0, 0), bounds=SearchBounds(max_depth=0))
        footprints = {c.unit_indices for c in result.complexes}
        assert footprints == {(0, 1), (2, 3)}

    def test_winners_are_complex_objects_with_units_and_records(self):
        substrate = decaying_chain_substrate()
        with config.override(**presets.iit4_2023):
            result = complexes(substrate, (0, 0, 0, 0), bounds=SearchBounds(max_depth=0))
        from pyphi.models.complex import Complex

        top = result.complexes[0]
        assert isinstance(top, Complex)
        assert top.is_maximal
        assert top.unit_indices == (0, 1)
        assert top.macro_units is not None and len(top.macro_units) == 2
        assert any(e.unit_indices == (1, 2) for e in top.excluded)
        assert result.maximal_complex is top

    def test_matches_micro_door_on_the_chain(self):
        from pyphi.substrate import complexes as micro_complexes

        substrate = decaying_chain_substrate()
        with config.override(**presets.iit4_2023):
            macro = complexes(substrate, (0, 0, 0, 0), bounds=SearchBounds(max_depth=0))
            micro = micro_complexes(substrate, (0, 0, 0, 0))
        assert {c.unit_indices for c in macro.complexes} == {
            c.unit_indices for c in micro
        }

    def test_iit3_rejected_eagerly(self):
        substrate = decaying_chain_substrate()
        state = (0, 0, 0, 0)
        with config.override(**presets.iit3):
            with pytest.raises(ValueError, match="IIT_3_0"):
                complexes(substrate, state, bounds=SearchBounds(max_depth=0))
            with pytest.raises(ValueError, match="IIT_3_0"):
                intrinsic_units(substrate, state, bounds=SearchBounds())
            with pytest.raises(ValueError, match="IIT_3_0"):
                valid_systems(substrate, state, bounds=SearchBounds())
            with pytest.raises(ValueError, match="IIT_3_0"):
                is_intrinsic_unit(substrate, micro_unit(0), state)
            with pytest.raises(ValueError, match="IIT_3_0"):
                competing_systems(substrate, micro_unit(0), state)

    def test_current_state_background_rejected_eagerly(self):
        import dataclasses

        import pyphi

        substrate = decaying_chain_substrate()
        state = (0, 0, 0, 0)
        iit = dataclasses.replace(
            presets.iit4_2026["iit"], background_conditioning="CONDITION_CURRENT_STATE"
        )
        match = "background_conditioning"
        with config.override(**{**presets.iit4_2026, "iit": iit}):
            with pytest.raises(ValueError, match=match):
                complexes(substrate, state, bounds=SearchBounds(max_depth=0))
            with pytest.raises(ValueError, match=match):
                pyphi.analyze(substrate, state, grains=SearchBounds(max_depth=0))
            with pytest.raises(ValueError, match=match):
                intrinsic_units(substrate, state, bounds=SearchBounds())
            with pytest.raises(ValueError, match=match):
                valid_systems(substrate, state, bounds=SearchBounds())
            with pytest.raises(ValueError, match=match):
                is_intrinsic_unit(substrate, micro_unit(0), state)
            with pytest.raises(ValueError, match=match):
                competing_systems(substrate, micro_unit(0), state)
            with pytest.raises(ValueError, match=match):
                SearchBounds(max_depth=0).estimate(substrate)
            with pytest.raises(ValueError, match=match):
                MacroSystem.from_micro(substrate, [micro_unit(0)], state)

    def test_chain_margins_count_beaten_rivals_only(self):
        from pyphi.substrate import complexes as micro_complexes

        substrate = decaying_chain_substrate()
        with config.override(**presets.iit4_2023):
            found = micro_complexes(substrate, (0, 0, 0, 0))
        by_idx = {c.unit_indices: c for c in found}
        ab, cd = by_idx[(0, 1)], by_idx[(2, 3)]
        # {A,B} beat the runner-up {B,C} (phi 0.1041...).
        assert ab.exclusion_margin == pytest.approx(0.21581964583210878, abs=1e-13)
        # {C,D} carries four higher-phi shadows ({B,C} among them); the
        # margin ignores them and measures the gap to the best beaten
        # rival, the singleton {C} (phi 0.0227...).
        shadows = [e for e in cd.excluded if e.phi > float(cd.phi)]
        assert len(shadows) == 4
        assert cd.exclusion_margin == pytest.approx(0.01439865646353308, abs=1e-13)
        assert cd.effectively_tied is False


class TestCrossDoorEquivalence:
    """substrate.complexes and the macro driver at max_depth=0 condense
    the same candidate landscape: every subset of micro units, evaluated
    as identity-unit systems (which reproduce System results exactly)."""

    @settings(max_examples=example_budget(8), deadline=None)
    @given(st.integers(min_value=0, max_value=10**6))
    def test_doors_agree_at_micro_grain(self, seed):
        from pyphi.substrate import complexes as micro_complexes

        rng = np.random.default_rng(seed)
        n = 3
        tpm = rng.uniform(0.05, 0.95, size=(2**n, n))
        substrate = Substrate(tpm)
        state = tuple(int(v) for v in rng.integers(0, 2, size=n))
        with config.override(**presets.iit4_2023):
            micro = micro_complexes(substrate, state)
            macro = complexes(substrate, state, bounds=SearchBounds(max_depth=0))
        assert {c.unit_indices for c in macro.complexes} == {
            c.unit_indices for c in micro
        }
        micro_phis = {c.unit_indices: float(c.phi) for c in micro}
        for c in macro.complexes:
            # identity macroing agrees with the direct System path at
            # config precision, not bit-for-bit: the macro construction
            # performs the same arithmetic in a different order, so the
            # values can differ in the last ulps
            assert float(c.phi) == pytest.approx(micro_phis[c.unit_indices], abs=1e-13)

    def test_fingerprint_dedupe_shadow_equality(self, monkeypatch):
        """Forcing full escalation (unique fingerprints) changes nothing."""
        substrate = tie_substrate()
        state = (0, 0, 0)
        bounds = SearchBounds(max_constituents=2)
        with config.override(**presets.iit4_2023):
            with_skip = complexes(substrate, state, bounds=bounds)

        from pyphi import condensation

        monkeypatch.setattr(condensation, "_fingerprint_key", lambda _system: object())
        with config.override(**presets.iit4_2023):
            without_skip = complexes(substrate, state, bounds=bounds)

        assert {c.unit_indices for c in with_skip.complexes} == {
            c.unit_indices for c in without_skip.complexes
        }
        assert [{tuple(s.macro_units) for s in clique} for clique in with_skip.ties] == [
            {tuple(s.macro_units) for s in clique} for clique in without_skip.ties
        ]

    def test_complexes_parallel_equals_sequential_on_the_chain(self):
        substrate = decaying_chain_substrate()
        state = (0, 0, 0, 0)
        enabled = {"parallel": True, "sequential_threshold": 1, "chunksize": 1}
        with config.override(**presets.iit4_2023):
            sequential = complexes(substrate, state, bounds=SearchBounds(max_depth=0))
            with config.override(
                parallel=True, parallel_macro_system_evaluation=enabled
            ):
                parallel = complexes(
                    substrate,
                    state,
                    bounds=SearchBounds(max_depth=0),
                )
        assert [c.unit_indices for c in sequential.complexes] == [
            c.unit_indices for c in parallel.complexes
        ]
        assert [float(c.phi) for c in sequential.complexes] == [
            float(c.phi) for c in parallel.complexes
        ]

    def test_exclusion_invariants_on_the_chain_sweep(self):
        """Accepted complexes are disjoint; every exclusion record names an
        overlapping, non-accepted candidate."""
        substrate = decaying_chain_substrate()
        with config.override(**presets.iit4_2023):
            result = complexes(substrate, (0, 0, 0, 0), bounds=SearchBounds(max_depth=0))

        footprints = [set(c.unit_indices) for c in result.complexes]
        for i, a in enumerate(footprints):
            for b in footprints[i + 1 :]:
                assert not (a & b)

        accepted = {c.unit_indices for c in result.complexes}
        for c in result.complexes:
            for record in c.excluded:
                # every exclusion record names a candidate that overlaps
                # this complex and was not itself accepted. NOTE: an
                # excluded candidate may carry HIGHER phi than the complex
                # whose record it appears in -- on the chain, {C,D}'s
                # records include {B,C} (phi 0.104 > 0.037), which was
                # carved away by {A,B}. That is the recursive semantics
                # working as intended; do not assert record.phi <= c.phi.
                # (With grains in play a record MAY name an accepted
                # complex's exact footprint -- a rival grain over the same
                # micro units; this sweep is micro-only, so footprints are
                # unique and the containment check below is valid.)
                assert set(record.unit_indices) & set(c.unit_indices)
                assert record.unit_indices not in accepted
        # the chain makes the higher-phi-excluded case concrete:
        by_units = {c.unit_indices: c for c in result.complexes}
        assert any(
            record.phi > float(by_units[(2, 3)].phi)
            for record in by_units[(2, 3)].excluded
        )


class TestPruneResolution:
    def test_auto_is_certified_under_2026(self):
        with config.override(**presets.iit4_2026):
            assert _certified_ceiling_modes() == (True, True)
            assert _resolve_prune(None) == "certified"

    def test_auto_is_certified_under_2023_directed_set_partition(self):
        with config.override(**presets.iit4_2023):
            # Under 2023 GID the II ceiling is disabled (unsound), while the
            # single-sender effect-perturbation ceiling certifies pruning.
            assert _certified_ceiling_modes() == (False, True)
            assert _resolve_prune(None) == "certified"
            assert _resolve_prune("certified") == "certified"

    @pytest.mark.parametrize(
        "extra",
        [
            {"system_partition_scheme": "DIRECTED_BIPARTITION"},
            {"sia_tie_resolution": "NEGATIVE_PHI"},
        ],
    )
    def test_auto_off_and_explicit_certified_raises_when_no_bound_applies(self, extra):
        with config.override(**presets.iit4_2023, **extra):
            assert _certified_ceiling_modes() == (False, False)
            assert _resolve_prune(None) == "off"
            with pytest.raises(ConfigurationError):
                _resolve_prune("certified")

    def test_2026_without_perturbation_still_uses_ii_ceiling(self):
        with config.override(
            **presets.iit4_2026, system_partition_scheme="DIRECTED_BIPARTITION"
        ):
            assert _certified_ceiling_modes() == (True, False)
            assert _resolve_prune(None) == "certified"

    def test_off_never_raises(self):
        with config.override(**presets.iit4_2023):
            assert _resolve_prune("off") == "off"
        with config.override(
            **presets.iit4_2023, system_partition_scheme="DIRECTED_BIPARTITION"
        ):
            assert _resolve_prune("off") == "off"
        with config.override(**presets.iit4_2026):
            assert _resolve_prune("off") == "off"

    def test_unknown_value_raises(self):
        with pytest.raises(ValueError):
            _resolve_prune("heuristic")


class TestIICeiling:
    def _cg_systems(self, groups):
        substrate = Substrate(CG_TPM, unit_labels=("A", "B", "C", "D"))
        state = (0, 0, 0, 0)
        return [
            MacroSystem.from_micro(
                substrate, tuple(micro_unit(i) for i in units), (state,)
            )
            for units in groups
        ]

    def test_ceiling_bounds_phi(self):
        with config.override(**presets.iit4_2026):
            for system in self._cg_systems([(0,), (0, 1), (0, 1, 2, 3)]):
                ceiling, state = _ii_ceiling(system)
                phi = float(system.sia().phi)
                assert phi <= ceiling or numerics.eq(phi, ceiling)
                assert state.cause is not None or ceiling == 0.0

    def test_sia_accepts_precomputed_system_state(self):
        with config.override(**presets.iit4_2026):
            (system,) = self._cg_systems([(0, 1)])
            _, state = _ii_ceiling(system)
            assert float(system.sia(system_state=state).phi) == float(system.sia().phi)

    @pytest.mark.parametrize("preset", [presets.iit4_2023, presets.iit4_2026])
    def test_compute_ceilings_merges_in_order(self, preset):
        with config.override(**preset):
            systems = self._cg_systems([(0,), (1,), (0, 1)])
            ceilings = {}
            _compute_ceilings(systems, ceilings, None)
            assert list(ceilings) == systems
            for system in systems:
                assert ceilings[system][0] == _certified_ceiling(system)[0]
                if preset is presets.iit4_2023:
                    assert ceilings[system][1] is None


def test_strictly_below():
    assert _strictly_below(0.5, 1.0)
    assert not _strictly_below(1.0, 1.0)
    assert not _strictly_below(1.0 - 1e-15, 1.0)  # tolerance-equal
    assert not _strictly_below(2.0, 1.0)


def _verdicts_equal(a, b):
    assert len(a) == len(b)
    for va, vb in zip(a, b, strict=True):
        assert va.constituents == vb.constituents
        assert va.background_apportionment == vb.background_apportionment
        assert va.verdict.valid == vb.verdict.valid
        assert va.verdict.reason == vb.verdict.reason
        assert numerics.eq(va.verdict.phi, vb.verdict.phi)
        assert va.verdict.num_competitors == vb.verdict.num_competitors


class TestEq16Gate:
    @pytest.mark.parametrize("preset", [presets.iit4_2023, presets.iit4_2026])
    def test_intrinsic_units_verdicts_match_off(self, preset):
        with config.override(**preset):
            substrate = Substrate(CG_TPM, unit_labels=("A", "B", "C", "D"))
            bounds = SearchBounds()
            off = intrinsic_units(substrate, (0, 0, 0, 0), bounds=bounds, prune="off")
            on = intrinsic_units(
                substrate, (0, 0, 0, 0), bounds=bounds, prune="certified"
            )
            assert off.units == on.units
            _verdicts_equal(off.verdicts, on.verdicts)

    @pytest.mark.parametrize("preset", [presets.iit4_2023, presets.iit4_2026])
    def test_competing_systems_identical(self, preset):
        with config.override(**preset):
            substrate = Substrate(CG_TPM, unit_labels=("A", "B", "C", "D"))
            bounds = SearchBounds()
            pool = intrinsic_units(
                substrate, (0, 0, 0, 0), bounds=bounds, prune="off"
            ).units
            macro = [u for u in pool if not _is_micro(u)]
            if not macro:
                pytest.skip("no macro units derived for this substrate")
            unit = macro[0]
            off = competing_systems(
                substrate, unit, (0, 0, 0, 0), bounds=bounds, prune="off"
            )
            on = competing_systems(
                substrate, unit, (0, 0, 0, 0), bounds=bounds, prune="certified"
            )
            assert off == on

    @pytest.mark.parametrize("preset", [presets.iit4_2023, presets.iit4_2026])
    def test_is_intrinsic_unit_matches_off(self, preset):
        with config.override(**preset):
            substrate = Substrate(CG_TPM, unit_labels=("A", "B", "C", "D"))
            bounds = SearchBounds()
            pool = intrinsic_units(
                substrate, (0, 0, 0, 0), bounds=bounds, prune="off"
            ).units
            macro = [u for u in pool if not _is_micro(u)]
            if not macro:
                pytest.skip("no macro units derived for this substrate")
            unit = macro[0]
            off = is_intrinsic_unit(
                substrate, unit, (0, 0, 0, 0), bounds=bounds, prune="off"
            )
            on = is_intrinsic_unit(
                substrate, unit, (0, 0, 0, 0), bounds=bounds, prune="certified"
            )
            assert off.valid == on.valid
            assert off.reason == on.reason
            assert numerics.eq(off.phi, on.phi)
            assert off.num_competitors == on.num_competitors


def _complexes_equal(off, on):
    assert len(off.complexes) == len(on.complexes)
    for a, b in zip(off.complexes, on.complexes, strict=True):
        assert a.unit_indices == b.unit_indices
        assert numerics.eq(float(a.sia.phi), float(b.sia.phi))
        assert a.macro_units == b.macro_units
    assert off.ties == on.ties


class TestCertifiedComplexes:
    def _run(self, substrate, state, bounds=None):
        bounds = bounds or SearchBounds()
        off = complexes(substrate, state, bounds=bounds, prune="off")
        on = complexes(substrate, state, bounds=bounds, prune="certified")
        return off, on

    @pytest.mark.parametrize("preset", [presets.iit4_2023, presets.iit4_2026])
    def test_equivalent_on_example_1(self, preset):
        with config.override(**preset):
            substrate = Substrate(CG_TPM, unit_labels=("A", "B", "C", "D"))
            off, on = self._run(substrate, (0, 0, 0, 0))
            _complexes_equal(off, on)

    @pytest.mark.parametrize("preset", [presets.iit4_2023, presets.iit4_2026])
    def test_equivalent_on_tie_substrate(self, preset):
        with config.override(**preset):
            substrate = tie_substrate()  # 3 units, symmetric A <-> C
            off, on = self._run(substrate, (0, 0, 0))
            _complexes_equal(off, on)
            # Tie members are never gated: every tied system was evaluated.
            for clique in on.ties:
                for system in clique:
                    matching = [
                        r for r in on.records if r.system == system and not r.gated
                    ]
                    assert matching

    @pytest.mark.parametrize("preset", [presets.iit4_2023, presets.iit4_2026])
    def test_equivalent_on_disjoint_complexes(self, preset):
        with config.override(**preset):
            substrate = decaying_chain_substrate()
            off, on = self._run(substrate, (0, 0, 0, 0))
            _complexes_equal(off, on)
            assert len(on.complexes) >= 2  # the fixture's two disjoint winners

    def test_reducible_gated_candidates_are_not_listed_as_excluded(self):
        # Under 'certified', candidates whose ii ceiling is 0 are certified
        # reducible (φₛ = 0) and so are not rivals of the complex.
        tpm = np.array(
            [
                [0.9, 0.0, 0.2],
                [0.9, 0.2, 0.5],
                [0.9, 0.5, 0.0],
                [1.0, 1.0, 0.0],
                [0.0, 0.9, 0.5],
                [0.9, 1.0, 0.2],
                [0.0, 0.2, 0.0],
                [0.9, 0.5, 0.5],
            ]
        )
        with config.override(**presets.iit4_2026):
            off, on = self._run(Substrate(tpm), (0, 0, 0))
            _complexes_equal(off, on)
            assert on.complexes[0].excluded == off.complexes[0].excluded
            # A candidate gated without its φₛ ever being computed.
            substrate = Substrate(CG_TPM, unit_labels=("A", "B", "C", "D"))
            _off, on = self._run(substrate, (0, 0, 0, 0))
        excluded = on.complexes[0].excluded
        assert any(e.gated for e in excluded)
        assert all(e.ii_ceiling > 0 for e in excluded if e.gated)
        # The card counts gated candidates apart from evaluated rivals,
        # since a gated candidate's φₛ was never computed and may be 0.
        rows = {
            r.label: r.value
            for sec in on.complexes[0]._describe(2).sections
            for r in sec.rows
        }
        num_gated = sum(e.gated for e in excluded)
        assert rows["Gated candidates (φₛ not computed)"] == num_gated
        assert rows["Excluded candidates"] == len(excluded) - num_gated

    @pytest.mark.parametrize("preset", [presets.iit4_2023, presets.iit4_2026])
    def test_gated_record_invariants(self, preset):
        with config.override(**preset):
            substrate = Substrate(CG_TPM, unit_labels=("A", "B", "C", "D"))
            _off, on = self._run(substrate, (0, 0, 0, 0))
            accepted = {c.unit_indices: float(c.sia.phi) for c in on.complexes}
            for record in on.records:
                assert (record.phi is None) == record.gated
                if record.gated:
                    assert record.ii_ceiling is not None
                    fp = set(_system_micro_indices(record.system.macro_units))
                    below_some_winner = any(
                        set(indices) & fp and _strictly_below(record.ii_ceiling, phi)
                        for indices, phi in accepted.items()
                    )
                    assert below_some_winner

    @pytest.mark.parametrize("preset", [presets.iit4_2023, presets.iit4_2026])
    def test_gate_bites_on_example_1(self, preset):
        with config.override(**preset):
            substrate = Substrate(CG_TPM, unit_labels=("A", "B", "C", "D"))
            off, on = self._run(substrate, (0, 0, 0, 0))
            evaluated = [r for r in on.records if not r.gated]
            gated = [r for r in on.records if r.gated]
            assert gated  # the gate actually fires
            assert len(evaluated) < len(off.records)

    @pytest.mark.parametrize("preset", [presets.iit4_2023, presets.iit4_2026])
    def test_gated_exclusion_records_present(self, preset):
        with config.override(**preset):
            substrate = Substrate(CG_TPM, unit_labels=("A", "B", "C", "D"))
            _off, on = self._run(substrate, (0, 0, 0, 0))
            gated_excl = [
                excl for c in on.complexes for excl in c.excluded if excl.gated
            ]
            for excl in gated_excl:
                assert excl.phi is None
                assert excl.ii_ceiling is not None
                repr(excl)  # display must not crash on a gated record

    @pytest.mark.parametrize("preset", [presets.iit4_2023, presets.iit4_2026])
    def test_off_matches_prior_shape(self, preset):
        with config.override(**preset):
            substrate = Substrate(CG_TPM, unit_labels=("A", "B", "C", "D"))
            off = complexes(substrate, (0, 0, 0, 0), bounds=SearchBounds(), prune="off")
            for record in off.records:
                assert record.phi is not None
                assert not record.gated

    def test_perturbation_bound_beats_ii_on_weakly_coupled_and_skips_ii(
        self, monkeypatch
    ):
        """On Marshall Fig. 2B (dancing_couples(0.01)), the perturbation ceiling
        is >10x tighter than the II ceiling on 3-unit subsets and gates systems
        in both 2023 and 2026, skipping _ii_ceiling calls in 2026."""
        from pyphi.formalism.iit4 import bounds as _bounds
        from pyphi.macro import search as _search

        substrate = dancing_couples(0.01)
        with config.override(**presets.iit4_2023):
            off23, on23 = self._run(substrate, SF_STATE)
            _complexes_equal(off23, on23)
            assert any(r.gated for r in on23.records)
        with config.override(**presets.iit4_2026):
            off26, on26 = self._run(substrate, SF_STATE)
            _complexes_equal(off26, on26)
            assert any(r.gated for r in on26.records)
            sys3 = MacroSystem.from_micro(
                substrate, (micro_unit(0), micro_unit(1), micro_unit(2)), (SF_STATE,)
            )
            ii, _ = _ii_ceiling(sys3)
            pert = _bounds._effect_perturbation_gating_ceiling(sys3)
            assert pert is not None
            assert pert < ii / 10.0

            # Perturbation pre-screening reduces _ii_ceiling calls and evaluations
            # vs II-only pruning.
            orig_ii = _search._ii_ceiling
            ii_calls = 0

            def counted_ii(system):
                nonlocal ii_calls
                ii_calls += 1
                return orig_ii(system)

            monkeypatch.setattr(_search, "_ii_ceiling", counted_ii)
            with_pert = complexes(substrate, SF_STATE, prune="certified", parallel=False)
            calls_with_pert = ii_calls

            ii_calls = 0
            monkeypatch.setattr(
                _search, "_certified_ceiling_modes", lambda: (True, False)
            )
            ii_only = complexes(substrate, SF_STATE, prune="certified", parallel=False)
            calls_ii_only = ii_calls

            _complexes_equal(with_pert, ii_only)
            assert calls_with_pert < calls_ii_only
            assert sum(not r.gated for r in with_pert.records) <= sum(
                not r.gated for r in ii_only.records
            )


# Minimal n = 2 witness refuting min(ii_c, ii_e) >= phi_s under the 2023
# GID measure (see test/formalism/test_ii_phi_witness.py).
# phi_s exceeds ii_e by ~0.054. It certifies that GID-mode gating is
# unsound and must remain unavailable.
GID_WITNESS_TPM = np.array(
    [
        [0.90294049, 0.74463958],
        [0.55496427, 0.24027935],
        [0.5432427, 0.42462247],
        [0.07088583, 0.84413472],
    ]
)


class TestCertifiedGateSoundnessGuard:
    def test_witness_violates_inequality_under_gid(self):
        with config.override(**presets.iit4_2023):
            substrate = Substrate(GID_WITNESS_TPM)
            system = System(substrate, (0, 1))
            sia = system.sia()
            ii_min = min(
                float(sia.system_state.cause.intrinsic_specification),
                float(sia.system_state.effect.intrinsic_specification),
            )
            phi = float(sia.phi)
            assert phi > ii_min
            assert not numerics.eq(phi, ii_min)

    def test_gid_uses_perturbation_not_ii_and_matches_off(self):
        with config.override(**presets.iit4_2023):
            assert _certified_ceiling_modes() == (False, True)
            substrate = Substrate(GID_WITNESS_TPM)
            off = complexes(substrate, (0, 1), bounds=SearchBounds(), prune="off")
            on = complexes(substrate, (0, 1), bounds=SearchBounds(), prune="certified")
            _complexes_equal(off, on)

    def test_certified_unavailable_when_no_bound_applies(self):
        with config.override(
            **presets.iit4_2023, system_partition_scheme="DIRECTED_BIPARTITION"
        ):
            substrate = Substrate(GID_WITNESS_TPM)
            with pytest.raises(ConfigurationError):
                complexes(substrate, (0, 1), bounds=SearchBounds(), prune="certified")

    def test_auto_resolves_off_when_no_bound_applies(self):
        with config.override(
            **presets.iit4_2023, system_partition_scheme="DIRECTED_BIPARTITION"
        ):
            substrate = Substrate(GID_WITNESS_TPM)
            result = complexes(substrate, (0, 1), bounds=SearchBounds())
            for record in result.records:
                assert record.phi is not None
                assert not record.gated


class TestCertifiedParallelEquivalence:
    @pytest.mark.parametrize("preset", [presets.iit4_2023, presets.iit4_2026])
    def test_parallel_equals_sequential(self, preset):
        with config.override(**preset):
            substrate = Substrate(CG_TPM, unit_labels=("A", "B", "C", "D"))
            seq = complexes(
                substrate,
                (0, 0, 0, 0),
                bounds=SearchBounds(),
                parallel=False,
                prune="certified",
            )
            par = complexes(
                substrate,
                (0, 0, 0, 0),
                bounds=SearchBounds(),
                parallel=True,
                prune="certified",
            )
            assert seq.records == par.records
            _complexes_equal(seq, par)


@pytest.mark.parametrize("preset", [presets.iit4_2023, presets.iit4_2026])
@settings(max_examples=example_budget(10), deadline=None)
@given(data=st.data())
def test_certified_equals_off_on_random_substrates(preset, data):
    tpm = data.draw(
        hnp.arrays(
            np.float64,
            (8, 3),
            elements=st.floats(0.05, 0.95, allow_nan=False),
        )
    )
    with config.override(**preset):
        substrate = Substrate(tpm)
        bounds = SearchBounds(max_constituents=2, max_update_grain=1)
        off = complexes(substrate, (0, 0, 0), bounds=bounds, prune="off")
        on = complexes(substrate, (0, 0, 0), bounds=bounds, prune="certified")
        _complexes_equal(off, on)


def test_grain_search_complexes_print_in_the_substrates_labels():
    """A complex found by the grain search names its units by the
    substrate's labels, as the same system analyzed directly does."""
    from pyphi import System
    from pyphi import examples

    substrate = examples.iit4_2023_fig1a_substrate()
    state = (0, 1, 1)
    with config.override(**presets.iit4_2026):
        found = complexes(substrate, state, bounds=SearchBounds(max_depth=0))
        direct = System(substrate, state, subset=(0, 1)).sia()
    by_units = {c.unit_indices: c for c in found.complexes}
    assert tuple(by_units[(0, 1)].sia.unit_labels) == ("A", "B")
    assert tuple(by_units[(2,)].sia.unit_labels) == ("C",)
    assert str(by_units[(0, 1)].sia.partition) == str(direct.partition)


def test_macro_units_are_labelled_by_their_joined_micro_labels():
    from pyphi import examples

    substrate = examples.iit4_2023_fig1a_substrate()
    unit = MacroUnit((0, 1), 1, (0, 1, 1, 0))
    with config.override(**presets.iit4_2026):
        system = MacroSystem.from_micro(substrate, (unit,), (0, 1, 1))
    assert tuple(system.substrate.unit_labels) == ("AB",)


def test_certified_prune_reports_the_rivals_and_margins_of_a_full_evaluation():
    """A candidate the certified cascade gates but whose φₛ was computed while
    deriving the units is an ordinary rival, so the excluded lists and the
    selection margins equal those of prune='off'."""
    cm = np.array([[1, 1, 0, 1], [1, 0, 1, 0], [0, 1, 1, 1], [1, 0, 1, 0]])
    rng = np.random.default_rng(21)
    tables = [{} for _ in range(4)]
    tpm = np.zeros((16, 4))
    for i in range(16):
        bits = [(i >> k) & 1 for k in range(4)]
        for j in range(4):
            key = tuple(bits[k] for k in range(4) if cm[k, j])
            if key not in tables[j]:
                tables[j][key] = rng.uniform(0.05, 0.95)
            tpm[i, j] = tables[j][key]
    substrate = Substrate(tpm, cm=cm)
    state = (1, 0, 1, 1)
    with config.override(**presets.iit4_2026):
        certified = complexes(substrate, state, prune="certified", progress=False)
        full = complexes(substrate, state, prune="off", progress=False)
    assert len(certified.complexes) == len(full.complexes) == 2

    assert certified.complexes == full.complexes
    assert not any(e.gated for c in certified.complexes for e in c.excluded)


@pytest.mark.parametrize(
    ("seed", "n", "extreme", "state", "bounds"),
    [
        (52, 3, 0.0, (0, 0, 1), SearchBounds()),
        (1, 4, 0.3, (0, 0, 1, 1), SearchBounds(max_constituents=2, max_depth=2)),
    ],
)
def test_certified_prune_reports_exact_exclusion_margins(
    seed, n, extreme, state, bounds
):
    """A gated rival that could set a complex's margin is evaluated, so the
    margin equals the full evaluation's."""
    from test.hypothesis_utils import random_substrate

    substrate = random_substrate(seed, n, extreme=extreme)
    with config.override(**presets.iit4_2026):
        certified = complexes(substrate, state, bounds=bounds, prune="certified")
        full = complexes(substrate, state, bounds=bounds, prune="off")
    assert [c.unit_indices for c in certified.complexes] == [
        c.unit_indices for c in full.complexes
    ]
    assert any(f.exclusion_margin is not None for f in full.complexes)
    for c, f in zip(certified.complexes, full.complexes, strict=True):
        if f.exclusion_margin is None:
            assert c.exclusion_margin is None
        else:
            assert c.exclusion_margin == pytest.approx(f.exclusion_margin)


def test_depth_two_discovery_has_complete_competitor_sets():
    rng = np.random.default_rng(626)
    marginals = []
    for _ in range(4):
        gate = rng.integers(0, 2, size=(2,) * 4)
        noise = rng.choice([0.02, 0.05, 0.1])
        on = np.where(gate, 1 - noise, noise)
        marginals.append(np.stack((1 - on, on), axis=-1))
    substrate = Substrate(marginals=marginals)
    state = tuple(int(v) for v in rng.integers(0, 2, size=4))
    bounds = SearchBounds(max_constituents=4, max_depth=2)
    with config.override(**presets.iit4_2026):
        result = intrinsic_units(
            substrate, state, bounds=bounds, prune="off", parallel=False
        )
        for entry in result.verdicts:
            unit = MacroUnit(
                entry.constituents,
                1,
                coarse_grain(
                    len(entry.constituents), on_counts={len(entry.constituents)}
                ),
                entry.background_apportionment,
            )
            checked = is_intrinsic_unit(
                substrate, unit, state, bounds=bounds, prune="off", parallel=False
            )
            assert entry.verdict == checked

    full = next(entry for entry in result.verdicts if entry.constituents == (0, 1, 2, 3))
    assert full.verdict.reason == Reason.NOT_MAXIMAL
    assert full.verdict.witness_phi is not None
    assert full.verdict.witness_phi > full.verdict.phi


@pytest.mark.parametrize(
    "preset,prune",
    [
        (presets.iit4_2023, "off"),
        (presets.iit4_2023, "certified"),
        (presets.iit4_2026, "off"),
        (presets.iit4_2026, "certified"),
    ],
)
def test_supplied_parent_must_have_intrinsic_children(preset, prune):
    # Raising A's retention in MIN makes a singleton beat the pair.
    # As a fixed unit the OR still beats the parent's five competitors.
    substrate = Substrate(
        np.array([[0.05, 0.05], [0.25, 0.06], [0.06, 0.05], [0.95, 0.95]])
    )
    history = ((0, 0),) * 4
    child = MacroUnit((0, 1), 1, (0, 1, 1, 1))
    parent = MacroUnit((child,), 2, blackbox(1, 2, (0,)))
    bounds = SearchBounds(max_constituents=2, max_update_grain=2, max_depth=2)
    options = {"bounds": bounds, "prune": prune, "parallel": False}
    with config.override(**preset, precision=13):
        pool = intrinsic_units(substrate, history, **options).units
        rejected = is_intrinsic_unit(substrate, child, history, **options)
        verdict = is_intrinsic_unit(substrate, parent, history, **options)
        local = MacroSystem.from_micro(substrate, (child,), history).sia()
        rivals = competing_systems(substrate, parent, history, **options)
        assert all(system.sia().phi < local.phi for system in rivals)
        assert verdict.phi == pytest.approx(float(local.phi))
    assert child not in pool and parent not in pool
    assert rejected.reason is Reason.NOT_MAXIMAL
    assert not verdict.valid and verdict.reason is Reason.INVALID_CONSTITUENT
    assert verdict.failed_constituent == (child, rejected)
    assert verdict.num_competitors == len(rivals) == 5
    assert verdict.witness is verdict.witness_phi is None


def test_supplied_grandchild_is_checked_using_one_pool(monkeypatch):
    from pyphi.macro import search

    substrate = Substrate(
        np.array([[0.05, 0.05], [0.25, 0.06], [0.06, 0.05], [0.95, 0.95]])
    )
    history = ((0, 0),) * 8
    child = MacroUnit((0, 1), 1, (0, 1, 0, 1))
    parent = MacroUnit((child,), 2, blackbox(1, 2, (0,)))
    root = MacroUnit((parent,), 2, blackbox(1, 2, (0,)))
    bounds = SearchBounds(max_constituents=2, max_update_grain=2, max_depth=3)
    calls = []
    derive = search._derive_units

    def counted(*args, **kwargs):
        calls.append(kwargs["within"])
        return derive(*args, **kwargs)

    monkeypatch.setattr(search, "_derive_units", counted)
    with config.override(**presets.iit4_2026, precision=13):
        verdict = is_intrinsic_unit(substrate, root, history, bounds=bounds)
    assert calls == [(0, 1)]
    for expected in (parent, child):
        assert not verdict.valid and verdict.reason is Reason.INVALID_CONSTITUENT
        unit, verdict = verdict.failed_constituent
        assert unit == expected
    assert verdict.reason is Reason.NOT_MAXIMAL
    assert verdict.failed_constituent is None


@pytest.mark.parametrize("preset", [presets.iit4_2023, presets.iit4_2026])
def test_supplied_complement_can_pass_without_pool_membership(preset):
    # Discovery keeps the OR representative only. Either labeling is a
    # valid child here, and each parent passes its own local comparison.
    substrate = min_substrate()
    bounds = SearchBounds(max_constituents=2, max_update_grain=2, max_depth=2)
    history = ((0, 0),) * 4
    with config.override(**preset):
        pool = intrinsic_units(substrate, history, bounds=bounds).units
        for table, generated in (((0, 1, 1, 1), True), ((1, 0, 0, 0), False)):
            child = MacroUnit((0, 1), 1, table)
            parent = MacroUnit((child,), 2, blackbox(1, 2, (0,)))
            assert (child in pool) is generated
            assert (parent in pool) is generated
            result = is_intrinsic_unit(substrate, parent, history, bounds=bounds)
            assert result.valid and result.reason is Reason.VALID


@pytest.mark.parametrize("method", [is_intrinsic_unit, competing_systems])
def test_supplied_hierarchy_validates_root_apportionment(method):
    substrate = bu_substrate()
    missing = MacroUnit((micro_unit(0, (2,)), 1), 1, (0, 1, 1, 1))
    outside = MacroUnit((0, 1), 1, (0, 1, 1, 1), (3,))
    with IIT_4_CONFIG:
        with pytest.raises(ValueError, match="subset of its parent's"):
            method(substrate, missing, (0, 0, 0))
        with pytest.raises(ValueError, match="outside the substrate"):
            method(substrate, outside, (0, 0, 0))


def test_supplied_meso_unit_cannot_compete_against_its_own_relabeling():
    # OR(OR(A, B), C) is a local winner. Before presentation matching
    # the same grouping could enter its own competitor set as a tie.
    sub = Substrate(
        np.array(
            [
                [6, 16, 5],
                [19, 30, 26],
                [20, 15, 27],
                [21, 4, 17],
                [29, 11, 24],
                [31, 12, 26],
                [7, 25, 14],
                [2, 12, 7],
            ]
        )
        / 32
    )
    history = ((0, 0, 0),) * 8
    bounds = SearchBounds(max_constituents=3, max_update_grain=2, max_depth=3)
    gate = (0, 1, 1, 1)
    ab = MacroUnit((0, 1), 1, gate)
    representations = (
        (ab, gate),
        (MacroUnit((1, 0), 1, gate), gate),
        (MacroUnit((0, 1), 1, (1, 0, 0, 0)), (1, 0, 1, 1)),
        (MacroUnit((micro_unit(0), micro_unit(1)), 1, gate), gate),
    )
    with config.override(**presets.iit4_2026, parallel=False):
        for pair, mapping in representations:
            triple = MacroUnit((pair, 2), 1, mapping)
            verdict = is_intrinsic_unit(sub, triple, history, bounds=bounds)
            assert verdict.valid and verdict.num_competitors == 26
            outer = MacroUnit((triple,), 2, blackbox(1, 2, (0,)))
            assert is_intrinsic_unit(sub, outer, history, bounds=bounds).valid
        # A unary node above a real meso unit has its own comparison.
        wrapper = MacroUnit((ab,), 1, (0, 1))
        assert (
            is_intrinsic_unit(sub, wrapper, history, bounds=bounds).reason
            is Reason.NOT_MAXIMAL
        )


def test_a_supplied_unit_is_recognized_however_its_constituents_are_described():
    sub = Substrate(
        np.array(
            [
                [10, 7, 1],
                [11, 16, 31],
                [27, 8, 1],
                [3, 20, 31],
                [10, 31, 1],
                [4, 31, 31],
                [28, 31, 1],
                [15, 31, 31],
            ]
        )
        / 32
    )
    history = ((0, 0, 0),) * 4
    bounds = SearchBounds(
        max_constituents=2,
        max_update_grain=2,
        max_depth=2,
        apportionment="ENUMERATE",
        max_background=1,
        mappings="EXHAUSTIVE",
    )
    end = (0, 0, 1, 1)
    a = MacroUnit((0,), 2, (0, 0, 0, 1), (2,))
    b = MacroUnit((1,), 2, end)
    # Complementing both time slices turns the AND into a NOR.
    recoded = MacroUnit((MacroUnit((0,), 1, (1, 0)),), 2, (1, 0, 0, 0), (2,))
    # The background of a constituent makes no difference to the unit's own TPM.
    nested = MacroUnit((micro_unit(0, (2,)),), 2, a.mapping, (2,))
    # Reading the other update makes another unit, and so does other background.
    earlier = MacroUnit((0,), 2, (0, 1, 0, 1), (2,))
    alone = MacroUnit((0,), 2, a.mapping)
    assert a.micro_mapping == recoded.micro_mapping == nested.micro_mapping

    def rivals(first):
        unit = MacroUnit((first, b), 1, (0, 1, 1, 1), (2,))
        return {
            s.macro_units for s in competing_systems(sub, unit, history, bounds=bounds)
        }

    with config.override(**presets.iit4_2026, parallel=False):
        reference = rivals(a)
        assert (a, b) not in reference
        assert rivals(recoded) == rivals(nested) == reference
        for other in (earlier, alone):
            assert (other, b) in reference
            assert rivals(other) == reference - {(other, b)} | {(a, b)}


def test_is_intrinsic_unit_rejects_grain_above_search_bounds():
    unit = MacroUnit((0,), 2, blackbox(1, 2, (0,)))
    with (
        IIT_4_CONFIG,
        pytest.raises(
            ValueError, match=r"micro_grain 2 exceeds bounds.max_micro_grain 1"
        ),
    ):
        is_intrinsic_unit(min_substrate(), unit, ((0, 0), (0, 0)))


def test_is_intrinsic_unit_requires_full_nested_grain_history():
    child = MacroUnit((0,), 2, blackbox(1, 2, (0,)))
    unit = MacroUnit((child,), 2, blackbox(1, 2, (0,)))
    bounds = SearchBounds(max_update_grain=2, max_depth=2)
    with IIT_4_CONFIG:
        with pytest.raises(ValueError, match="at least 4 entries"):
            is_intrinsic_unit(min_substrate(), unit, [(0, 0)] * 3, bounds=bounds)
        is_intrinsic_unit(min_substrate(), unit, [(0, 0)] * 4, bounds=bounds)


def test_ceiling_uses_highest_specification_in_tied_state_family(monkeypatch):
    epsilon = 10.0**-config.numerics.precision
    higher = SimpleNamespace(intrinsic_specification=0.4 + 0.75 * epsilon)
    cause = SimpleNamespace(intrinsic_specification=0.4, ties=(higher,))
    effect = SimpleNamespace(intrinsic_specification=0.5, ties=())
    state = SimpleNamespace(cause=cause, effect=effect)
    monkeypatch.setattr(
        "pyphi.formalism.iit4.system_intrinsic_specification", lambda *_a, **_kw: state
    )

    with config.override(**presets.iit4_2026):
        ceiling, specification = _ii_ceiling(object())

    incumbent = 0.4 + 1.5 * epsilon
    assert specification is state
    assert _strictly_below(cause.intrinsic_specification, incumbent)
    assert ceiling == higher.intrinsic_specification
    assert not _strictly_below(ceiling, incumbent)


def _copy_nor_substrate():
    """W copies S, S is NOR(W, C) and C copies S.

    ``(1, 0, 0)`` has no predecessor; ``(1, 0, 1)`` has one. Both lead to
    ``(0, 0, 0)``.
    """
    states = [tuple((i >> k) & 1 for k in range(3)) for i in range(8)]
    tpm = np.array([[s, 1 - (w | c), s] for w, s, c in states], dtype=float)
    return Substrate(tpm, unit_labels=("W", "S", "C"))


UNREACHABLE_START = [(1, 0, 0), (0, 0, 0)]
REACHABLE_START = [(1, 0, 1), (0, 0, 0)]
TWO_STEP = SearchBounds(max_constituents=3, max_update_grain=2)


def _caught(search, history, **kwargs):
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        result = search(_copy_nor_substrate(), history, **kwargs)
    return result, [w for w in caught if issubclass(w.category, PyPhiWarning)]


def _two_step_records(result):
    return [
        r
        for r in result.records
        if any(unit.micro_grain == 2 for unit in r.system.macro_units)
    ]


@pytest.mark.parametrize("prune", ["certified", "off"])
@pytest.mark.parametrize("search", [complexes, intrinsic_units, valid_systems])
def test_search_warns_once_about_candidates_dropped_as_unreachable(search, prune):
    with IIT_4_CONFIG:
        result, caught = _caught(search, UNREACHABLE_START, bounds=TWO_STEP, prune=prune)
    (warning,) = caught
    assert "12 with longest micro grain 2" in str(warning.message)
    assert "longest micro grain 1" not in str(warning.message)
    assert warning.filename == __file__
    if search is complexes:
        assert len(result.records) == 27
        assert not _two_step_records(result)


@pytest.mark.parametrize(
    ("history", "bounds"),
    [(REACHABLE_START, TWO_STEP), ((0, 0, 0), SearchBounds(max_constituents=3))],
)
@pytest.mark.parametrize("search", [complexes, intrinsic_units, valid_systems])
def test_search_without_dropped_candidates_is_silent(search, history, bounds):
    with IIT_4_CONFIG:
        result, caught = _caught(search, history, bounds=bounds)
    assert not caught
    if search is complexes and bounds is TWO_STEP:
        assert len(result.records) == 39
        assert len(_two_step_records(result)) == 12


def test_dropped_candidate_warning_is_the_same_in_parallel():
    def run():
        return _caught(analyze, UNREACHABLE_START, grains=TWO_STEP)

    with IIT_4_CONFIG:
        sequential, (expected,) = run()
        enabled = {"parallel": True, "sequential_threshold": 1, "chunksize": 1}
        with config.override(
            parallel=True,
            parallel_workers=2,
            parallel_macro_system_evaluation=enabled,
        ):
            parallel, (warning,) = run()
    assert str(warning.message) == str(expected.message)
    assert warning.filename == expected.filename == __file__
    assert parallel == sequential
