"""Tests for pyphi.macro.estimate: the grain-search cost pre-flight."""

import itertools
from collections import Counter

import numpy as np
import pytest

from pyphi import config
from pyphi import estimate_analysis
from pyphi.conf import presets
from pyphi.core.tpm.factored import FactoredTPM
from pyphi.macro.estimate import SearchEstimate
from pyphi.macro.estimate import _num_mappings
from pyphi.macro.estimate import estimate_search
from pyphi.macro.search import SearchBounds
from pyphi.macro.search import _assemble_systems
from pyphi.macro.search import _candidates
from pyphi.macro.search import _variants
from pyphi.macro.search import candidate_mappings
from pyphi.macro.search import complexes
from pyphi.macro.units import micro_unit
from pyphi.substrate import Substrate
from pyphi.substrate_generator import random_substrate


def _units(n):
    """A substrate of ``n`` units; the estimate reads only its size."""
    return random_substrate(n, seed=0)


def _listed(n, bounds, subset=None):
    """The candidates, units and systems of a search in which every unit is valid.

    They are listed with the functions of the search itself. Returns the numbers of
    candidates and of units after each level, and the systems by their number of units.
    """
    indices = tuple(range(n)) if subset is None else tuple(subset)
    last = pool = [micro_unit(index) for index in indices]
    judgments = []
    units = []
    for _ in range(bounds.max_depth):
        candidates = [
            candidate
            for size in range(1, min(len(indices), bounds.max_micro_units) + 1)
            for footprint in itertools.combinations(indices, size)
            for candidate in _candidates(footprint, pool, n, bounds)
            if any(unit in last for unit in candidate.constituents)
        ]
        last = [
            unit
            for V, W, update_grain in candidates
            for unit in _variants(V, W, bounds, update_grain)
        ]
        pool = [*pool, *last]
        judgments.append(len(candidates))
        units.append(len(pool))
        if not last:
            break
    systems = Counter(map(len, _assemble_systems(pool, bounds)))
    return tuple(judgments), tuple(units), systems


class TestCounts:
    @pytest.mark.parametrize(
        ("n", "bounds"),
        [
            (4, {}),
            (3, {"max_micro_units": 2, "max_depth": 3}),
            (4, {"max_micro_units": 2, "max_update_grain": 2}),
            (3, {"mappings": "EXHAUSTIVE"}),
            (2, {"max_update_grain": 3, "max_depth": 2}),
            (
                3,
                {
                    "max_micro_units": 2,
                    "max_update_grain": 2,
                    "max_depth": 2,
                    "apportionment": "ENUMERATE",
                    "max_background": 1,
                },
            ),
            (
                4,
                {
                    "max_micro_units": 2,
                    "max_update_grain": 2,
                    "apportionment": "ENUMERATE",
                    "max_background": 2,
                },
            ),
        ],
    )
    def test_counts_equal_those_of_a_full_listing(self, n, bounds):
        bounds = SearchBounds(**bounds)
        with config.override(presets.iit4_2026):
            est = estimate_search(_units(n), bounds=bounds)
        judgments, units, systems = _listed(n, bounds)
        assert est.judgments_by_level == judgments
        assert est.worst_case_pool_by_level == units
        assert est.systems_by_unit_count == systems
        assert est.distinct_systems_upper_bound == systems.total()

    @pytest.mark.parametrize(
        ("n", "subset", "bounds"),
        [
            (4, (), {}),
            (4, (0,), {}),
            (4, (0, 2), {}),
            (4, (0, 1, 2), {}),
            (4, (0, 1, 2, 3), {}),
            (4, (0, 2), {"max_depth": 0}),
            (5, (0, 1), {"max_micro_units": 2, "max_update_grain": 2}),
            (
                5,
                (0, 1),
                {
                    "max_micro_units": 2,
                    "max_update_grain": 2,
                    "apportionment": "ENUMERATE",
                    "max_background": 1,
                },
            ),
            (
                5,
                (0, 1),
                {
                    "max_micro_units": 2,
                    "max_update_grain": 2,
                    "apportionment": "ENUMERATE",
                    "max_background": 2,
                },
            ),
            (
                4,
                (1, 3),
                {
                    "max_micro_units": 2,
                    "max_update_grain": 2,
                    "max_depth": 2,
                    "apportionment": "ENUMERATE",
                    "max_background": 2,
                },
            ),
            (
                4,
                (2,),
                {
                    "max_micro_units": 2,
                    "max_update_grain": 2,
                    "max_depth": 2,
                    "apportionment": "ENUMERATE",
                    "max_background": 2,
                },
            ),
            (5, (0, 2, 4), {"mappings": "EXHAUSTIVE", "max_micro_units": 3}),
        ],
    )
    def test_subset_counts_equal_those_of_a_full_listing(self, n, subset, bounds):
        bounds = SearchBounds(**bounds)
        with config.override(presets.iit4_2026):
            est = estimate_search(_units(n), subset=subset, bounds=bounds)
        judgments, units, systems = _listed(n, bounds, subset=subset)
        assert est.n == len(subset)
        assert est.subset == (None if len(subset) == n else tuple(sorted(subset)))
        assert est.judgments_by_level == judgments
        assert est.worst_case_pool_by_level == units
        assert est.systems_by_unit_count == systems
        assert est.distinct_systems_upper_bound == systems.total()

    def test_subset_estimate_accepts_labels_and_normalizes_full_subset(self):
        substrate = Substrate(
            np.full((8, 3), 0.5),
            unit_labels=("A", "B", "C"),
        )
        with config.override(presets.iit4_2026):
            by_indices = estimate_search(substrate, subset=(0, 2))
            by_labels = estimate_search(substrate, subset=("C", "A"))
            via_bounds = SearchBounds().estimate(substrate, subset=("A", "C"))
            full = estimate_search(substrate)
            all_units = estimate_search(substrate, subset=("C", "A", "B"))
        assert by_indices == by_labels == via_bounds
        assert by_indices.n == 2
        assert by_indices.subset == (0, 2)
        assert all_units == full
        assert all_units.subset is None

    def test_subset_estimate_display_card_and_empty_subset(self):
        with config.override(presets.iit4_2026):
            full = estimate_search(_units(4))
            restricted = estimate_search(_units(4), subset=(0, 2))
            empty = estimate_search(_units(4), subset=())
        assert "Subset" not in repr(full)
        assert "subset=" not in full._describe(2).compact
        desc = restricted._describe(2)
        rows = {
            row.label: row.value for section in desc.sections for row in section.rows
        }
        assert rows["Subset"] == "0,2"
        assert desc.compact.startswith("SearchEstimate(subset=0,2, ")
        assert desc.sections[1].label == "Systems by unit count"
        empty_desc = empty._describe(2)
        assert len(empty_desc.sections) == 1
        assert empty.distinct_systems_upper_bound == 0
        assert empty.partition_sweeps_upper_bound == 0
        assert empty.partitions_capped is False
        assert empty_desc.compact.startswith("SearchEstimate(subset=∅, ")

    def test_large_networks_are_counted_at_once(self):
        """Listing the systems of 12 units would take hours."""
        with config.override(presets.iit4_2026):
            est = estimate_search(_units(12), bounds=SearchBounds(max_micro_units=1))
            assert est.distinct_systems_upper_bound == 2**12 - 1
            est = estimate_search(_units(12))
        assert est.distinct_systems_upper_bound == 55_499_193_335
        assert "≤ 55,499,193,335" in est._describe(2).compact

    def test_min_defaults_worst_case(self):
        # n=2 at default bounds: one candidate decomposition ({0},{1}),
        # whose 5 FAMILIES-mapped variants join the pool.
        est = estimate_search(_units(2), bounds=SearchBounds())
        assert est.judgments_by_level == (1,)
        assert est.worst_case_pool_by_level == (7,)  # 2 micro + 5 variants
        assert est.distinct_systems_upper_bound == 8
        assert est.systems_by_unit_count == {1: 7, 2: 1}
        assert est.is_exact is False

    def test_min_exhaustive_worst_case(self):
        est = estimate_search(_units(2), bounds=SearchBounds(mappings="EXHAUSTIVE"))
        assert est.distinct_systems_upper_bound == 10  # 3 + 7 mappings

    def test_depth_zero_is_exact(self):
        est = estimate_search(_units(2), bounds=SearchBounds(max_depth=0))
        assert est.is_exact is True
        assert est.judgments_by_level == ()
        assert est.distinct_systems_upper_bound == 3  # {0}, {1}, {0,1}
        assert est.systems_by_unit_count == {1: 2, 2: 1}

    def test_depth_zero_counts_subsets(self):
        est = estimate_search(_units(3), bounds=SearchBounds(max_depth=0))
        assert est.distinct_systems_upper_bound == 7  # nonempty subsets
        assert est.systems_by_unit_count == {1: 3, 2: 3, 3: 1}

    def test_exhaustive_above_cap_raises_without_running(self):
        bounds = SearchBounds(mappings="EXHAUSTIVE", max_micro_units=4, exhaustive_cap=8)
        with pytest.raises(ValueError, match="exhaustive_cap"):
            estimate_search(_units(4), bounds=bounds)

    def test_monotone_in_depth(self):
        shallow = estimate_search(_units(3), bounds=SearchBounds(max_depth=0))
        deep = estimate_search(_units(3), bounds=SearchBounds(max_depth=1))
        assert deep.distinct_systems_upper_bound >= shallow.distinct_systems_upper_bound

    def test_partitions_capped_does_not_pollute_exactness(self, monkeypatch):
        from pyphi import partition

        # Built-in closed-form schemes count exact partitions past the cap.
        with config.override(presets.iit4_2023):
            est_closed = estimate_search(_units(10), bounds=SearchBounds(max_depth=0))
        assert est_closed.is_exact is True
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
        with config.override(presets.iit4_2023):
            est = estimate_search(_units(10), bounds=SearchBounds(max_depth=0))
        assert est.is_exact is True
        assert est.partitions_capped is True
        assert est.distinct_systems_upper_bound == 1023

    def test_estimate_and_search_require_binary_units(self):
        rng = np.random.default_rng(0)
        factors = [rng.dirichlet(np.ones(k), size=(2, 3)) for k in (2, 3)]
        substrate = Substrate(FactoredTPM(factors))
        message = r"must be binary; got alphabet sizes \(2, 3\)"
        with config.override(presets.iit4_2026):
            with pytest.raises(ValueError, match=message):
                estimate_analysis(substrate, grains=True)
            with pytest.raises(ValueError, match=message):
                complexes(substrate, (0, 0))

    def test_estimate_requires_iit4(self):
        with (
            config.override(presets.iit3),
            pytest.raises(ValueError, match="IIT_3_0"),
        ):
            estimate_search(_units(2), bounds=SearchBounds())


class TestAgainstRealSweeps:
    def test_min_defaults_estimate_equals_records(self):
        from test.macro.test_macro_criteria import min_substrate

        substrate = min_substrate()
        with config.override(presets.iit4_2023):
            result = complexes(substrate, (0, 0), bounds=SearchBounds())
        est = SearchBounds().estimate(substrate)
        # Worst case achieved: min's only candidate decomposition passes.
        assert est.distinct_systems_upper_bound == len(result.records) == 8

    def test_min_exhaustive_estimate_equals_records(self):
        from test.macro.test_macro_criteria import min_substrate

        substrate = min_substrate()
        bounds = SearchBounds(mappings="EXHAUSTIVE")
        with config.override(presets.iit4_2023):
            result = complexes(substrate, (0, 0), bounds=bounds)
        est = bounds.estimate(substrate)
        assert est.distinct_systems_upper_bound == len(result.records) == 10

    def test_bu_depth_zero_exact(self):
        from test.macro.test_macro_criteria import bu_substrate

        substrate = bu_substrate()
        bounds = SearchBounds(max_depth=0)
        with config.override(presets.iit4_2023):
            result = complexes(substrate, (0, 0, 0), bounds=bounds)
        est = bounds.estimate(substrate)
        # The universe state is reachable, so every micro candidate's cause
        # TPM reaches its state and none is discarded at run time.
        assert est.distinct_systems_upper_bound == 7
        assert len(result.records) == 7

    def test_bu_defaults_upper_bound(self):
        from test.macro.test_macro_criteria import bu_substrate

        substrate = bu_substrate()
        with config.override(presets.iit4_2023):
            result = complexes(substrate, (0, 0, 0), bounds=SearchBounds())
        est = SearchBounds().estimate(substrate)
        assert est.distinct_systems_upper_bound >= len(result.records)

    def test_min_depth_zero_exact_against_records(self):
        from test.macro.test_macro_criteria import min_substrate

        substrate = min_substrate()
        bounds = SearchBounds(max_depth=0)
        with config.override(presets.iit4_2023):
            result = complexes(substrate, (0, 0), bounds=bounds)
        est = bounds.estimate(substrate)
        assert est.is_exact is True
        assert est.distinct_systems_upper_bound == len(result.records) == 3

    @pytest.mark.parametrize("max_micro_units", [2, 4])
    def test_first_level_judgments_match_the_search(self, max_micro_units):
        """The search judges each decomposition once per update grain, so the
        first level's judgment count must count each grain."""
        from pyphi import examples
        from pyphi.macro.search import intrinsic_units

        substrate = examples.grid3_substrate()
        bounds = SearchBounds(
            max_depth=1, max_update_grain=2, max_micro_units=max_micro_units
        )
        with config.override(presets.iit4_2026):
            result = intrinsic_units(substrate, ((0, 0, 0), (0, 0, 0)), bounds=bounds)
            est = bounds.estimate(substrate)
        # The search's verdicts open with one trivial verdict per micro unit.
        assert est.judgments_by_level == (len(result.verdicts) - len(substrate),)

    def test_chain_depth_zero_upper_bound(self):
        from test.macro.test_macro_search import decaying_chain_substrate

        substrate = decaying_chain_substrate()
        bounds = SearchBounds(max_depth=0)
        with config.override(presets.iit4_2023):
            result = complexes(substrate, (0, 0, 0, 0), bounds=bounds)
        est = bounds.estimate(substrate)
        # 15 nonempty subsets enumerated; unreachable-state candidates
        # (if any) are discarded at run time, so records may be fewer.
        assert est.distinct_systems_upper_bound == 15
        assert est.distinct_systems_upper_bound >= len(result.records)


class TestPartitionWeights:
    def test_partition_counts_pinned(self):
        # Measured values under DIRECTED_SET_PARTITION.
        with config.override(presets.iit4_2023):
            est = estimate_search(_units(5), bounds=SearchBounds(max_depth=0))
        assert est.partitions_by_unit_count == {
            1: 1,
            2: 3,
            3: 22,
            4: 150,
            5: 1061,
        }

    def test_partition_sweeps_are_weighted_sum(self):
        with config.override(presets.iit4_2023):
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


@pytest.mark.parametrize("num_constituents", [1, 2, 3, 4])
@pytest.mark.parametrize("update_grain", [1, 2, 3])
@pytest.mark.parametrize("mappings", ["FAMILIES", "EXHAUSTIVE"])
def test_number_of_mappings(num_constituents, update_grain, mappings):
    if mappings == "EXHAUSTIVE" and num_constituents * update_grain > 3:
        pytest.skip("too many mappings to list")
    bounds = SearchBounds(mappings=mappings)
    listed = candidate_mappings(num_constituents, update_grain, bounds)
    assert _num_mappings(num_constituents, update_grain, bounds) == len(listed)


def test_estimate_search_matches_search_bounds_estimate():
    import inspect

    function = inspect.signature(estimate_search).parameters
    method = inspect.signature(SearchBounds.estimate).parameters
    assert next(iter(function)) == "substrate"
    assert (
        function["subset"].kind
        is method["subset"].kind
        is inspect.Parameter.KEYWORD_ONLY
    )
    assert function["bounds"].kind is inspect.Parameter.KEYWORD_ONLY
    assert function["formalism"].kind is method["formalism"].kind
    with config.override(presets.iit4_2026):
        substrate = _units(3)
        bounds = SearchBounds(max_depth=0)
        assert estimate_search(substrate, bounds=bounds) == bounds.estimate(substrate)
        assert estimate_search(
            substrate, subset=(0, 2), bounds=bounds
        ) == bounds.estimate(substrate, subset=(0, 2))


def test_estimate_search_accepts_formalism_override():
    """formalism= applies only for the call, even when active config is IIT 3.0."""
    bounds = SearchBounds(max_depth=0)
    with config.override(presets.iit3):
        est_fn = estimate_search(_units(3), bounds=bounds, formalism="IIT_4_0_2023")
        est_meth = bounds.estimate(_units(3), formalism="IIT_4_0_2023")
        assert config.iit_version == "IIT_3_0"
    assert est_fn == est_meth
    assert est_fn.distinct_systems_upper_bound == 7
