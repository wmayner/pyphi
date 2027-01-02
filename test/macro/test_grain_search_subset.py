"""Tests for restricting grain-search candidates to a subset of units."""

from __future__ import annotations

import itertools
import json
import warnings

import numpy as np
import pytest

import pyphi
from pyphi import analyze
from pyphi import config
from pyphi import estimate_analysis
from pyphi import serialize
from pyphi.conf import presets
from pyphi.core.tpm.factored import FactoredTPM
from pyphi.display import LOW
from pyphi.macro import ComplexesResult
from pyphi.macro import IntrinsicUnitsResult
from pyphi.macro import SearchBounds
from pyphi.macro import complexes
from pyphi.macro import estimate_search
from pyphi.macro import intrinsic_units
from pyphi.macro import valid_systems
from pyphi.macro.tpm import _system_micro_indices
from pyphi.substrate import Substrate


def _recurrent_plus_readout(seed: int, n_rec: int = 4, n_readout: int = 2):
    """Recurrent units 0..n_rec-1 driving feedforward readout units with no outputs."""
    n = n_rec + n_readout
    rng = np.random.default_rng(seed)
    weights = rng.normal(size=(n_rec, n))
    weights /= np.abs(weights).sum(axis=0)
    states = np.array([s[::-1] for s in itertools.product((0, 1), repeat=n)])
    tpm = 1.0 / (1.0 + np.exp(-2.4 * (2 * states[:, :n_rec] - 1) @ weights))
    labels = tuple(f"R{i}" for i in range(n_rec)) + tuple(
        f"O{i}" for i in range(n_readout)
    )
    state = tuple(int(x) for x in rng.integers(0, 2, n))
    return Substrate(tpm, unit_labels=labels), state


def _pure_inputs_plus_recurrent(seed: int = 3):
    """Two pure-input units (no inputs) driving three recurrent units."""
    n_in, n_rec = 2, 3
    n = n_in + n_rec
    rng = np.random.default_rng(seed)
    weights = rng.normal(size=(n, n_rec))
    weights /= np.abs(weights).sum(axis=0)
    states = np.array([s[::-1] for s in itertools.product((0, 1), repeat=n)])
    rec_tpm = 1.0 / (1.0 + np.exp(-2.4 * (2 * states - 1) @ weights))
    input_tpm = np.broadcast_to(np.array([0.3, 0.7]), (2**n, n_in))
    tpm = np.hstack([input_tpm, rec_tpm])
    state = tuple(int(x) for x in rng.integers(0, 2, n))
    return Substrate(tpm, unit_labels=("I0", "I1", "R0", "R1", "R2")), state


def _relay_substrate():
    """3-unit cycle A -> M -> B -> A with self-loops on A and B.

    At update grain 2 with apportionment="ENUMERATE", unit M (index 2) mediates
    A -> B when apportioned as background to a macro unit inside (A, B).
    """
    states = np.array([s[::-1] for s in itertools.product((0, 1), repeat=3)])
    p_a = 0.05 + 0.15 * states[:, 0] + 0.75 * states[:, 1]
    p_b = 0.05 + 0.15 * states[:, 1] + 0.75 * states[:, 2]
    p_m = 0.05 + 0.90 * states[:, 0]
    return Substrate(np.column_stack([p_a, p_b, p_m]), unit_labels=("A", "B", "M"))


def _summary(result: ComplexesResult):
    return [(c.unit_indices, c.macro_units, float(c.phi)) for c in result.complexes]


@pytest.mark.parametrize("preset", [presets.iit4_2026, presets.iit4_2023])
def test_readout_units_excluded_by_subset_match_full_search(preset):
    """Feedforward readout units have no outputs, so restricting candidates to the
    recurrent layer gives the same complexes, φₛ, and intrinsic units within the
    subset while evaluating far fewer candidates."""
    substrate, state = _recurrent_plus_readout(seed=1, n_rec=4, n_readout=2)
    rec = (0, 1, 2, 3)
    with config.override(preset, progress_bars=False):
        full = complexes(substrate, state, parallel=False)
        restricted = complexes(substrate, state, subset=rec, parallel=False)
        iu_full = intrinsic_units(substrate, state, parallel=False)
        iu_sub = intrinsic_units(substrate, state, subset=rec, parallel=False)
        vs_full = valid_systems(substrate, state, parallel=False)
        vs_sub = valid_systems(substrate, state, subset=rec, parallel=False)

    assert restricted.subset == rec
    assert full.subset is None
    assert len(restricted.records) < len(full.records)
    assert [u for u, _, _ in _summary(restricted)] == [u for u, _, _ in _summary(full)]
    assert [m for _, m, _ in _summary(restricted)] == [m for _, m, _ in _summary(full)]
    assert [p for _, _, p in _summary(restricted)] == pytest.approx(
        [p for _, _, p in _summary(full)], abs=1e-12
    )
    assert iu_sub.subset == rec
    assert iu_full.subset is None
    assert iu_sub.units == tuple(
        u for u in iu_full.units if set(u.micro_constituents) <= set(rec)
    )
    assert vs_sub == tuple(
        s for s in vs_full if set(_system_micro_indices(s.macro_units)) <= set(rec)
    )


def test_readout_units_still_act_as_background():
    """Changing the state of readout units outside ``subset`` changes φₛ for
    systems inside ``subset`` through cause-side background conditioning, unlike
    dropping the readout units from the substrate."""
    substrate, state = _recurrent_plus_readout(seed=1, n_rec=4, n_readout=2)
    rec = (0, 1, 2, 3)
    flipped = (*state[:4], 1 - state[4], 1 - state[5])
    with config.override(presets.iit4_2026, progress_bars=False):
        a = complexes(substrate, state, subset=rec, parallel=False)
        b = complexes(substrate, flipped, subset=rec, parallel=False)
    phis_a = {r.system.macro_units: r.phi for r in a.records}
    phis_b = {r.system.macro_units: r.phi for r in b.records}
    shared = phis_a.keys() & phis_b.keys()
    assert shared
    assert any(not np.isclose(phis_a[k], phis_b[k], atol=1e-9) for k in shared)


def test_pure_input_units_excluded_by_subset_match_full_search_and_condition_bg():
    """Units with no inputs cannot belong to any complex, so restricting ``subset``
    to the remaining units matches the full search while their state still
    conditions systems inside ``subset``."""
    substrate, state = _pure_inputs_plus_recurrent(seed=3)
    rec = (2, 3, 4)
    flipped = (1 - state[0], 1 - state[1], *state[2:])
    with config.override(presets.iit4_2026, progress_bars=False):
        full = complexes(substrate, state, parallel=False)
        restricted = complexes(substrate, state, subset=rec, parallel=False)
        other = complexes(substrate, flipped, subset=rec, parallel=False)
    assert len(restricted.records) < len(full.records)
    assert [u for u, _, _ in _summary(restricted)] == [u for u, _, _ in _summary(full)]
    assert [m for _, m, _ in _summary(restricted)] == [m for _, m, _ in _summary(full)]
    assert [p for _, _, p in _summary(restricted)] == pytest.approx(
        [p for _, _, p in _summary(full)], abs=1e-12
    )
    phis_a = {r.system.macro_units: r.phi for r in restricted.records}
    phis_b = {r.system.macro_units: r.phi for r in other.records}
    assert any(
        not np.isclose(phis_a[k], phis_b[k], atol=1e-9)
        for k in phis_a.keys() & phis_b.keys()
    )


def test_bidirectionally_connected_subset_differs_and_records_subset(tmp_path):
    """When units inside ``subset`` connect bidirectionally to units outside it,
    Eq. 20 omits overlapping supersets, so the restricted complexes differ from
    the full search. The result records ``subset`` on its object, card, and saved
    files."""
    substrate, state = _recurrent_plus_readout(seed=1, n_rec=4, n_readout=2)
    with config.override(presets.iit4_2026, progress_bars=False):
        full = complexes(substrate, state, parallel=False)
        part = analyze(substrate, state, subset=(0, 1), grains=True, parallel=False)
        iu_part = intrinsic_units(substrate, state, subset=(0, 1), parallel=False)

    full_in_01 = [
        (c.unit_indices, c.macro_units)
        for c in full.complexes
        if set(c.unit_indices) <= {0, 1}
    ]
    part_found = [(c.unit_indices, c.macro_units) for c in part.complexes]
    assert part_found != full_in_01
    assert part.subset == (0, 1)
    assert all(type(i) is int for i in part.subset)

    card = repr(part)
    assert "Subset" in card
    assert "R0,R1" in card
    assert "Complexes" in card
    assert "Candidate systems" in card
    assert "Unresolved ties" in card
    assert "R0,R1" in part._repr_html_()
    assert "Subset" not in repr(full)
    with config.override(repr_verbosity=LOW):
        assert repr(part).startswith("ComplexesResult(subset=R0,R1, ")
        assert "subset=" not in repr(full)

    iu_card = repr(iu_part)
    assert "Subset" in iu_card
    assert "0,1" in iu_card
    assert "Units" in iu_card
    assert "Verdicts" in iu_card
    with config.override(repr_verbosity=LOW):
        assert repr(iu_part).startswith("IntrinsicUnitsResult(subset=0,1, ")

    for suffix in ("result.json", "result.mpk"):
        path = tmp_path / suffix
        part.save(path)
        loaded = ComplexesResult.load(path)
        assert loaded == part
        assert loaded.subset == (0, 1)

    iu_path = tmp_path / "iu.json"
    pyphi.save(iu_part, iu_path)
    loaded_iu = pyphi.load(iu_path)
    assert loaded_iu == iu_part
    assert loaded_iu.subset == (0, 1)


def test_plot_complexes_shows_subset_in_title():
    pytest.importorskip("plotly")
    substrate, state = _recurrent_plus_readout(seed=1, n_rec=4, n_readout=2)
    with config.override(presets.iit4_2026, progress_bars=False):
        full = complexes(substrate, state, parallel=False)
        part = complexes(substrate, state, subset=("R0", "R1"), parallel=False)
        empty = complexes(substrate, state, subset=(), parallel=False)
    assert " in " not in full.plot().layout.title.text
    assert "in R0,R1" in part.plot().layout.title.text
    assert "in ∅" in empty.plot().layout.title.text


def test_temporal_grain_and_external_background_apportionment_with_subset():
    """With ``max_update_grain > 1`` and ``apportionment="ENUMERATE"``, units
    outside ``subset`` stay available as apportioned background while never
    entering a candidate's micro constituents."""
    substrate = _relay_substrate()
    history = ((0, 0, 0), (0, 0, 0))
    bounds = SearchBounds(
        max_micro_units=2,
        max_update_grain=2,
        apportionment="ENUMERATE",
        max_background=1,
    )
    with config.override(presets.iit4_2026, progress_bars=False):
        iu_full = intrinsic_units(substrate, history, bounds=bounds, parallel=False)
        iu_sub = intrinsic_units(
            substrate, history, subset=("A", "B"), bounds=bounds, parallel=False
        )
        vs_full = valid_systems(substrate, history, bounds=bounds, parallel=False)
        vs_sub = valid_systems(
            substrate, history, subset=("A", "B"), bounds=bounds, parallel=False
        )
        res = analyze(
            substrate, history, subset=("A", "B"), grains=bounds, parallel=False
        )
        est = estimate_analysis(substrate, subset=("A", "B"), grains=bounds)
        est_two_unit = estimate_search(Substrate(np.full((4, 2), 0.5)), bounds=bounds)

    assert res.subset == (0, 1)
    assert iu_sub.subset == (0, 1)
    # Unit M (index 2) is outside subset (0, 1), never a micro constituent, yet
    # is apportioned as background to temporal macro units over (0, 1).
    assert any(2 in u.background_apportionment for u in iu_sub.units)
    assert any(
        2 in u.background_apportionment
        for r in res.records
        for u in r.system.macro_units
    )
    assert all(
        set(_system_micro_indices(r.system.macro_units)) <= {0, 1} for r in res.records
    )
    assert iu_sub.units == tuple(
        u for u in iu_full.units if set(u.micro_constituents) <= {0, 1}
    )
    assert vs_sub == tuple(
        s for s in vs_full if set(_system_micro_indices(s.macro_units)) <= {0, 1}
    )
    assert est.distinct_systems_upper_bound >= len(res.records)
    assert est.distinct_systems_upper_bound > est_two_unit.distinct_systems_upper_bound


def test_subset_labels_order_numpy_ints_full_normalization_and_parallel():
    substrate = _relay_substrate()
    state = (0, 0, 0)
    with config.override(presets.iit4_2026, progress_bars=False):
        by_idx = complexes(substrate, state, subset=(0, 1), parallel=False)
        by_rev_idx = complexes(substrate, state, subset=(1, 0), parallel=False)
        by_labels = complexes(substrate, state, subset=("B", "A"), parallel=False)
        by_np = complexes(
            substrate, state, subset=[np.int64(1), np.int64(0)], parallel=False
        )
        by_analyze = analyze(
            substrate, state, subset=("B", "A"), grains=True, parallel=False
        )
        parallel = complexes(substrate, state, subset=("A", "B"), parallel=True)
        full = complexes(substrate, state, parallel=False)
        all_units = complexes(substrate, state, subset=("M", "A", "B"), parallel=False)
        iu_all = intrinsic_units(
            substrate, state, subset=("M", "A", "B"), parallel=False
        )

    assert by_idx == by_rev_idx == by_labels == by_np == by_analyze == parallel
    assert by_idx.subset == (0, 1)
    assert all(type(i) is int for i in by_idx.subset)
    assert all_units == full
    assert all_units.subset is None
    assert iu_all.subset is None
    assert "Subset" not in repr(iu_all)
    with config.override(repr_verbosity=LOW):
        assert "subset=" not in repr(iu_all)


def test_empty_subset_returns_empty_results_and_checks_binary(tmp_path):
    substrate = _relay_substrate()
    state = (0, 0, 0)
    with config.override(presets.iit4_2026, progress_bars=False):
        res = complexes(substrate, state, subset=())
        via_analyze = analyze(substrate, state, subset=(), grains=True)
        iu = intrinsic_units(substrate, state, subset=())
        vs = valid_systems(substrate, state, subset=())
        est = estimate_analysis(substrate, subset=(), grains=True)

    assert res == via_analyze
    assert res.subset == ()
    assert res.complexes == ()
    assert res.records == ()
    assert res.ties == ()
    assert not res.maximal_complex
    assert len(res.to_pandas()) == 0
    assert "Subset" in repr(res)
    assert "∅" in repr(res)
    assert "subset=∅" in res._describe(LOW).compact
    path = tmp_path / "empty.json"
    res.save(path)
    assert ComplexesResult.load(path) == res

    assert iu == IntrinsicUnitsResult(units=(), verdicts=(), subset=())
    assert vs == ()
    assert est.n == 0
    assert est.subset == ()
    assert est.distinct_systems_upper_bound == 0

    # Non-binary substrates are still refused even when subset is empty.
    rng = np.random.default_rng(0)
    factors = [rng.dirichlet(np.ones(k), size=(2, 3)) for k in (2, 3)]
    non_binary = Substrate(FactoredTPM(factors))
    with (
        config.override(presets.iit4_2026),
        pytest.raises(ValueError, match="must be binary"),
    ):
        complexes(non_binary, (0, 0), subset=())


@pytest.mark.parametrize(
    ("bad_subset", "exc"),
    [
        (("Z",), ValueError),
        ((9,), ValueError),
        ((-1,), ValueError),
        ((0, 0), ValueError),
        ("AB", TypeError),
        (0, TypeError),
        ([True, False, False], ValueError),
    ],
)
def test_invalid_subset_rejected_across_grain_entry_points(bad_subset, exc):
    substrate = _relay_substrate()
    state = (0, 0, 0)
    with config.override(presets.iit4_2026, progress_bars=False):
        for call in (
            lambda: complexes(substrate, state, subset=bad_subset),
            lambda: intrinsic_units(substrate, state, subset=bad_subset),
            lambda: valid_systems(substrate, state, subset=bad_subset),
            lambda: estimate_search(substrate, subset=bad_subset),
            lambda: SearchBounds().estimate(substrate, subset=bad_subset),
            lambda: analyze(substrate, state, subset=bad_subset, grains=True),
            lambda: estimate_analysis(substrate, subset=bad_subset, grains=True),
        ):
            with pytest.raises(exc):
                call()


def test_loading_legacy_results_without_subset_defaults_to_none():
    """Files written before ``subset`` existed omit the key and must load cleanly
    with ``subset=None``."""
    substrate = _relay_substrate()
    state = (0, 0, 0)
    with config.override(presets.iit4_2026, progress_bars=False):
        res = complexes(substrate, state, parallel=False)
        iu = intrinsic_units(substrate, state, parallel=False)

    for obj in (res, iu):
        encoded = json.loads(serialize.dumps(obj))
        # Ensure the payload has no "subset" key on the result object (as older files do).
        assert all(
            "subset" not in row
            for row in encoded["content"]["objects"]
            if isinstance(row, dict)
        )
        with warnings.catch_warnings():
            warnings.simplefilter("error")
            loaded = serialize.loads(serialize.dumps(obj))
        assert loaded == obj
        assert loaded.subset is None
