"""Tests for the macro-construction intermediate cache."""

import functools
from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace
from itertools import product

import numpy as np
import pytest

import pyphi
from pyphi import config
from pyphi.conf import presets
from pyphi.conf.infrastructure import InfrastructureConfig
from pyphi.macro import tpm as macro_tpm_module
from pyphi.macro.search import complexes
from pyphi.macro.tpm import macro_tpms
from pyphi.macro.units import MacroUnit
from pyphi.macro.units import blackbox
from pyphi.macro.units import coarse_grain
from pyphi.substrate import Substrate
from test.macro.test_macro_goldens import BBX_UNITS
from test.macro.test_macro_goldens import CG_UNITS
from test.macro.test_macro_tpm import CG_TPM
from test.macro.test_macro_tpm import _bbx_micro_tpm

CG_STATE = (0, 0, 0, 0)
BBX_ONES = (1,) * 8

# Same footprints as CG_UNITS, different mapping.
CG_VARIANT_UNITS = tuple(
    MacroUnit(unit.constituents, 1, coarse_grain(2, on_counts={1, 2}))
    for unit in CG_UNITS
)


@pytest.fixture(autouse=True)
def _fresh_cache():
    macro_tpm_module._CONSTRUCTION_CACHE.cache_clear()
    yield
    macro_tpm_module._CONSTRUCTION_CACHE.cache_clear()


class TestConfigOption:
    def test_default_on(self):
        assert InfrastructureConfig().cache_macro_construction is True
        assert pyphi.config.infrastructure.cache_macro_construction is True

    def test_validation_rejects_non_bool(self):
        with pytest.raises(ValueError):
            InfrastructureConfig(cache_macro_construction="yes")

    def test_top_level_override_routes(self):
        with pyphi.config.override(cache_macro_construction=False):
            assert pyphi.config.infrastructure.cache_macro_construction is False
        assert pyphi.config.infrastructure.cache_macro_construction is True


@pytest.fixture
def computed(monkeypatch):
    """The units whose transition probabilities are computed, one after the other."""
    units = []
    original = macro_tpm_module._from_micro_states

    @functools.wraps(original)
    def recorded(substrate, unit, *args):
        units.append(unit)
        return original(substrate, unit, *args)

    monkeypatch.setattr(macro_tpm_module, "_from_micro_states", recorded)
    return units


class TestReuse:
    def test_systems_share_what_is_computed_for_a_common_unit(self, computed):
        substrate = Substrate(CG_TPM)
        first, second = CG_UNITS
        changed = CG_VARIANT_UNITS[1]
        with config.override(**presets.iit4_2023):
            macro_tpms(substrate, (first, second), (CG_STATE,))
            macro_tpms(substrate, (first, changed), (CG_STATE,))
        assert computed == [first, second, changed]

    def test_a_search_computes_each_unit_once(self, computed):
        with config.override(**presets.iit4_2023, progress_bars=False, parallel=False):
            shared = complexes(Substrate(CG_TPM), CG_STATE)
            assert len(computed) == len(set(computed))
            units = len(computed)
            computed.clear()
            with config.override(cache_macro_construction=False):
                fresh = complexes(Substrate(CG_TPM), CG_STATE)
            assert len(computed) > 10 * units
        assert [(r.system, r.phi) for r in shared.records] == [
            (r.system, r.phi) for r in fresh.records
        ]
        assert shared.complexes == fresh.complexes
        assert shared.ties == fresh.ties

    def test_flag_off_bypasses_cache_entirely(self):
        cache = macro_tpm_module._CONSTRUCTION_CACHE
        substrate = Substrate(CG_TPM)
        with config.override(**presets.iit4_2023, cache_macro_construction=False):
            macro_tpms(substrate, CG_UNITS, (CG_STATE,))
            macro_tpms(substrate, CG_VARIANT_UNITS, (CG_STATE,))
        assert cache.cache_info() == (0, 0, None, 0)


def _factor_bytes(factored_pair):
    """All factor arrays of a (T_c, T_e) pair as bytes, order-stable."""
    return tuple(
        (tpm.factor(i) + 0.0).tobytes()
        for tpm in factored_pair
        for i in range(tpm.n_units)
    )


BBX_APPORTIONED_UNIT = MacroUnit(
    BBX_UNITS[0].constituents,
    BBX_UNITS[0].update_grain,
    BBX_UNITS[0].mapping,
    background_apportionment=(4, 5, 6, 7),
)

CONSTRUCTION_CASES = {
    "cg": (lambda: Substrate(CG_TPM), CG_UNITS, (CG_STATE,)),
    "bbx_grain2": (
        lambda: Substrate(_bbx_micro_tpm()),
        BBX_UNITS,
        (BBX_ONES, BBX_ONES),
    ),
    "bbx_apportioned": (
        lambda: Substrate(_bbx_micro_tpm()),
        (BBX_APPORTIONED_UNIT,),
        (BBX_ONES, BBX_ONES),
    ),
}


class TestByteIdentity:
    @pytest.mark.parametrize("name", sorted(CONSTRUCTION_CASES))
    def test_cache_on_off_and_hit_paths_agree_exactly(self, name):
        make_substrate, units, history = CONSTRUCTION_CASES[name]
        cache = macro_tpm_module._CONSTRUCTION_CACHE
        with config.override(**presets.iit4_2023):
            with config.override(cache_macro_construction=False):
                off = _factor_bytes(macro_tpms(make_substrate(), units, history))
            substrate = make_substrate()
            cold = _factor_bytes(macro_tpms(substrate, units, history))
            hits_before = cache.cache_info().hits
            warm = _factor_bytes(macro_tpms(substrate, units, history))
            assert cache.cache_info().hits > hits_before  # found in the cache
        assert cold == off
        assert warm == off


def _perturbed_cg_tpm(value):
    tpm = np.array(CG_TPM, copy=True)
    tpm[0, 0] = value
    return tpm


class TestIsolation:
    def test_shared_units_in_different_systems_and_states(self):
        """The background and the other units also bear on a unit's probabilities."""
        substrate = Substrate(np.random.default_rng(5).random((32, 5)))
        pair, single = (
            MacroUnit(sites, 2, blackbox(len(sites), 2, (0,)))
            for sites in ((0, 1), (2,))
        )
        systems = [
            (pair,),
            (replace(pair, background_apportionment=(3,)),),
            (replace(pair, background_apportionment=(3, 4)),),
            (pair, single),
            (pair, replace(single, background_apportionment=(3,))),
        ]
        histories = [((x,) * 5, (y,) * 5) for x, y in ((1, 1), (0, 1), (1, 0))]
        cases = list(product(systems, histories))
        with config.override(**presets.iit4_2023):
            shared = [_factor_bytes(macro_tpms(substrate, *case)) for case in cases]
            with config.override(cache_macro_construction=False):
                fresh = [_factor_bytes(macro_tpms(substrate, *case)) for case in cases]
        assert shared == fresh
        assert len(set(fresh)) == len(cases)

    def test_substrates_with_identical_unit_keys_never_share(self):
        """Two substrates, same units/footprint/grain/apportionment — the
        only key difference is the substrate fingerprint."""
        a = Substrate(CG_TPM)
        b = Substrate(_perturbed_cg_tpm(0.123))
        assert a._fingerprint != b._fingerprint
        with config.override(**presets.iit4_2023):
            macro_tpms(a, CG_UNITS, (CG_STATE,))
            b_cached = _factor_bytes(macro_tpms(b, CG_UNITS, (CG_STATE,)))
            with config.override(cache_macro_construction=False):
                b_fresh = _factor_bytes(
                    macro_tpms(
                        Substrate(_perturbed_cg_tpm(0.123)), CG_UNITS, (CG_STATE,)
                    )
                )
                a_fresh = _factor_bytes(
                    macro_tpms(Substrate(CG_TPM), CG_UNITS, (CG_STATE,))
                )
        assert b_cached == b_fresh  # b never picked up a's entries
        assert b_cached != a_fresh  # the perturbation is visible through it


class TestConcurrency:
    def test_concurrent_variant_construction_is_consistent(self):
        """Concurrent constructions sharing cache keys produce the same
        bytes as a cache-off build (exercised under the free-threaded CI
        lane; a benign double-compute is allowed, corruption is not)."""
        substrate = Substrate(CG_TPM)
        variant_sets = [CG_UNITS, CG_VARIANT_UNITS] * 4
        with config.override(**presets.iit4_2023):
            with ThreadPoolExecutor(max_workers=4) as pool:
                results = list(
                    pool.map(
                        lambda units: _factor_bytes(
                            macro_tpms(substrate, units, (CG_STATE,))
                        ),
                        variant_sets,
                    )
                )
            with config.override(cache_macro_construction=False):
                expected = {
                    id(units): _factor_bytes(macro_tpms(substrate, units, (CG_STATE,)))
                    for units in (CG_UNITS, CG_VARIANT_UNITS)
                }
        for units, result in zip(variant_sets, results, strict=True):
            assert result == expected[id(units)]
