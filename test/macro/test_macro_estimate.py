"""Tests for pyphi.macro.estimate: the grain-search cost pre-flight."""

import pytest

from pyphi import config
from pyphi.conf import presets
from pyphi.macro.estimate import SearchEstimate
from pyphi.macro.estimate import estimate_search
from pyphi.macro.search import SearchBounds
from pyphi.substrate_generator import random_substrate


def _units(n):
    """A substrate of ``n`` units; the estimate reads only its size."""
    return random_substrate(n, seed=0)


class TestCountingWalk:
    def test_min_defaults_worst_case(self):
        # n=2 at default bounds: one candidate decomposition ({0},{1});
        # judgment evaluates it + its two singleton competitors; its 5
        # FAMILIES-mapped variants join the pool; the sweep adds them.
        est = estimate_search(_units(2), bounds=SearchBounds())
        assert est.judgments_by_level == (1,)
        assert est.worst_case_pool_by_level == (7,)  # 2 micro + 5 variants
        assert est.assemblies_upper_bound == 8
        assert est.distinct_systems_upper_bound == 8
        assert est.systems_by_unit_count == {1: 7, 2: 1}
        assert est.construction_keys_upper_bound == 3
        assert est.is_exact is False
        assert est.truncated is False

    def test_min_exhaustive_worst_case(self):
        est = estimate_search(_units(2), bounds=SearchBounds(mappings="EXHAUSTIVE"))
        assert est.distinct_systems_upper_bound == 10  # 3 + 7 mappings

    def test_depth_zero_is_exact(self):
        est = estimate_search(_units(2), bounds=SearchBounds(max_depth=0))
        assert est.is_exact is True
        assert est.judgments_by_level == ()
        assert est.distinct_systems_upper_bound == 3  # {0}, {1}, {0,1}
        assert est.assemblies_upper_bound == 3
        assert est.systems_by_unit_count == {1: 2, 2: 1}

    def test_depth_zero_counts_subsets(self):
        est = estimate_search(_units(3), bounds=SearchBounds(max_depth=0))
        assert est.distinct_systems_upper_bound == 7  # nonempty subsets
        assert est.systems_by_unit_count == {1: 3, 2: 3, 3: 1}

    def test_truncation(self):
        est = estimate_search(_units(4), bounds=SearchBounds(), limit=5)
        assert est.truncated is True
        assert est.is_exact is False
        assert 0 < est.distinct_systems_upper_bound <= 5

    def test_exhaustive_above_cap_raises_without_running(self):
        bounds = SearchBounds(
            mappings="EXHAUSTIVE", max_constituents=4, exhaustive_cap=8
        )
        with pytest.raises(ValueError, match="exhaustive_cap"):
            estimate_search(_units(4), bounds=bounds)

    def test_monotone_in_depth(self):
        shallow = estimate_search(_units(3), bounds=SearchBounds(max_depth=0))
        deep = estimate_search(_units(3), bounds=SearchBounds(max_depth=1))
        assert deep.distinct_systems_upper_bound >= shallow.distinct_systems_upper_bound

    def test_partitions_capped_does_not_pollute_exactness(self, monkeypatch):
        from pyphi import partition

        # Built-in closed-form schemes count exact partitions past the cap.
        with config.override(**presets.iit4_2023):
            est_closed = estimate_search(_units(10), bounds=SearchBounds(max_depth=0))
        assert est_closed.is_exact is True
        assert est_closed.truncated is False
        assert est_closed.partitions_capped is False
        assert 10 in est_closed.partitions_by_unit_count
        assert est_closed.distinct_systems_upper_bound == 1023

        # Custom enumerating schemes still cap partition counting without
        # polluting system-enumeration exactness.
        def custom_scheme(nodes, unit_labels=None):
            yield tuple(nodes)

        monkeypatch.setitem(
            partition.system_partition_types.store,
            "DIRECTED_SET_PARTITION",
            custom_scheme,
        )
        with config.override(**presets.iit4_2023):
            est = estimate_search(_units(10), bounds=SearchBounds(max_depth=0))
        assert est.is_exact is True
        assert est.truncated is False
        assert est.partitions_capped is True
        assert est.distinct_systems_upper_bound == 1023

    def test_estimate_requires_iit4(self):
        with (
            config.override(**presets.iit3),
            pytest.raises(ValueError, match="IIT_3_0"),
        ):
            estimate_search(_units(2), bounds=SearchBounds())


class TestAgainstRealSweeps:
    def test_min_defaults_estimate_equals_records(self):
        from pyphi.macro.search import complexes
        from test.macro.test_macro_criteria import min_substrate

        substrate = min_substrate()
        with config.override(**presets.iit4_2023):
            result = complexes(substrate, (0, 0), bounds=SearchBounds())
        est = SearchBounds().estimate(substrate)
        # Worst case achieved: min's only candidate decomposition passes.
        assert est.distinct_systems_upper_bound == len(result.records) == 8

    def test_min_exhaustive_estimate_equals_records(self):
        from pyphi.macro.search import complexes
        from test.macro.test_macro_criteria import min_substrate

        substrate = min_substrate()
        bounds = SearchBounds(mappings="EXHAUSTIVE")
        with config.override(**presets.iit4_2023):
            result = complexes(substrate, (0, 0), bounds=bounds)
        est = bounds.estimate(substrate)
        assert est.distinct_systems_upper_bound == len(result.records) == 10

    def test_bu_depth_zero_exact(self):
        from pyphi.macro.search import complexes
        from test.macro.test_macro_criteria import bu_substrate

        substrate = bu_substrate()
        bounds = SearchBounds(max_depth=0)
        with config.override(**presets.iit4_2023):
            result = complexes(substrate, (0, 0, 0), bounds=bounds)
        est = bounds.estimate(substrate)
        # The universe state is reachable, so every micro candidate's cause
        # TPM reaches its state and none is discarded at run time.
        assert est.distinct_systems_upper_bound == 7
        assert len(result.records) == 7

    def test_bu_defaults_upper_bound(self):
        from pyphi.macro.search import complexes
        from test.macro.test_macro_criteria import bu_substrate

        substrate = bu_substrate()
        with config.override(**presets.iit4_2023):
            result = complexes(substrate, (0, 0, 0), bounds=SearchBounds())
        est = SearchBounds().estimate(substrate)
        assert est.distinct_systems_upper_bound >= len(result.records)

    def test_min_depth_zero_exact_against_records(self):
        from pyphi.macro.search import complexes
        from test.macro.test_macro_criteria import min_substrate

        substrate = min_substrate()
        bounds = SearchBounds(max_depth=0)
        with config.override(**presets.iit4_2023):
            result = complexes(substrate, (0, 0), bounds=bounds)
        est = bounds.estimate(substrate)
        assert est.is_exact is True
        assert est.distinct_systems_upper_bound == len(result.records) == 3

    @pytest.mark.parametrize("max_constituents", [2, 4])
    def test_first_level_judgments_match_the_search(self, max_constituents):
        """The search judges each decomposition once per update grain, so the
        first level's judgment count must count each grain."""
        from pyphi import examples
        from pyphi.macro.search import intrinsic_units

        substrate = examples.grid3_substrate()
        bounds = SearchBounds(
            max_depth=1, max_update_grain=2, max_constituents=max_constituents
        )
        with config.override(**presets.iit4_2026):
            result = intrinsic_units(substrate, ((0, 0, 0), (0, 0, 0)), bounds=bounds)
            est = bounds.estimate(substrate)
        # The search's verdicts open with one trivial verdict per micro unit.
        assert est.judgments_by_level == (len(result.verdicts) - len(substrate),)

    def test_chain_depth_zero_upper_bound(self):
        from pyphi.macro.search import complexes
        from test.macro.test_macro_search import decaying_chain_substrate

        substrate = decaying_chain_substrate()
        bounds = SearchBounds(max_depth=0)
        with config.override(**presets.iit4_2023):
            result = complexes(substrate, (0, 0, 0, 0), bounds=bounds)
        est = bounds.estimate(substrate)
        # 15 nonempty subsets enumerated; unreachable-state candidates
        # (if any) are discarded at run time, so records may be fewer.
        assert est.distinct_systems_upper_bound == 15
        assert est.distinct_systems_upper_bound >= len(result.records)


class TestPartitionWeights:
    def test_partition_counts_pinned(self):
        # Measured values under DIRECTED_SET_PARTITION.
        with config.override(**presets.iit4_2023):
            est = estimate_search(_units(5), bounds=SearchBounds(max_depth=0))
        assert est.partitions_by_unit_count == {
            1: 1,
            2: 3,
            3: 22,
            4: 150,
            5: 1061,
        }

    def test_partition_sweeps_are_weighted_sum(self):
        with config.override(**presets.iit4_2023):
            est = estimate_search(_units(3), bounds=SearchBounds(max_depth=0))
        expected = sum(
            est.systems_by_unit_count[m] * est.partitions_by_unit_count[m]
            for m in est.systems_by_unit_count
        )
        assert est.partition_sweeps_upper_bound == expected
        # n=3 subsets: 3 singletons + 3 pairs + 1 triple.
        assert expected == 3 * 1 + 3 * 3 + 1 * 22


class TestSurfaces:
    def test_display_card_headline_rows(self):
        est = estimate_search(_units(2), bounds=SearchBounds())
        desc = est._describe(verbosity=2)
        rows = {
            row.label: row.value for section in desc.sections for row in section.rows
        }
        assert "Candidate systems" in rows
        assert "Partition sweeps" in rows
        assert rows["Truncated"] is est.truncated
        assert "m = 1" in rows  # bucket section

    def test_qualifier_tracks_exactness(self):
        exact = estimate_search(_units(2), bounds=SearchBounds(max_depth=0))
        bound = estimate_search(_units(2), bounds=SearchBounds())
        assert "= 3" in exact._describe(2).compact
        assert "≤ 8" in bound._describe(2).compact

    def test_pandas_record_scalars(self):
        est = estimate_search(_units(2), bounds=SearchBounds())
        record = est._pandas_record()
        assert record["distinct_systems_upper_bound"] == 8
        assert record["is_exact"] is False

    def test_package_exports(self):
        import pyphi.macro

        assert pyphi.macro.SearchEstimate is SearchEstimate
        assert pyphi.macro.estimate_search is estimate_search


class TestPrimitiveAgreement:
    @pytest.mark.parametrize("size", [1, 2, 3])
    @pytest.mark.parametrize("max_grain", [1, 2, 3])
    def test_variant_multiplicity_matches_variants(self, size, max_grain):
        from pyphi.macro.estimate import _StandIn
        from pyphi.macro.estimate import _variant_standins
        from pyphi.macro.search import _update_grains
        from pyphi.macro.search import _variants
        from pyphi.macro.units import micro_unit

        bounds = SearchBounds(max_update_grain=max_grain)
        V_real = tuple(micro_unit(i) for i in range(size))
        V_standin = tuple(_StandIn((i,), 1, ()) for i in range(size))
        real = sum(
            len(_variants(V_real, (), bounds, update_grain))
            for update_grain in _update_grains(V_real, bounds)
        )
        standins = _variant_standins(V_standin, (), bounds, base=1)
        assert sum(s.multiplicity for s in standins) == real

    def test_counts_monotone_in_limit(self):
        estimates = [
            estimate_search(_units(4), bounds=SearchBounds(), limit=lim)
            for lim in (5, 50, 500, 1_000_000)
        ]
        counts = [e.distinct_systems_upper_bound for e in estimates]
        assert counts == sorted(counts)
        assert estimates[-1].truncated is False


def test_estimate_search_matches_search_bounds_estimate():
    import inspect

    function = inspect.signature(estimate_search).parameters
    method = inspect.signature(SearchBounds.estimate).parameters
    assert next(iter(function)) == "substrate"
    assert function["bounds"].kind is inspect.Parameter.KEYWORD_ONLY
    assert function["formalism"].kind is method["formalism"].kind
    assert function["limit"].kind is method["limit"].kind
    with config.override(**presets.iit4_2026):
        substrate = _units(3)
        bounds = SearchBounds(max_depth=0)
        assert estimate_search(substrate, bounds=bounds) == bounds.estimate(substrate)


def test_estimate_search_accepts_formalism_override():
    """formalism= applies only for the call, even when active config is IIT 3.0."""
    bounds = SearchBounds(max_depth=0)
    with config.override(**presets.iit3):
        est_fn = estimate_search(_units(3), bounds=bounds, formalism="IIT_4_0_2023")
        est_meth = bounds.estimate(_units(3), formalism="IIT_4_0_2023")
        assert config.formalism.iit.version == "IIT_3_0"
    assert est_fn == est_meth
    assert est_fn.distinct_systems_upper_bound == 7
