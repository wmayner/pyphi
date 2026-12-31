"""Tests for scoped CES analysis, connected-mechanism enumeration, and >63u compact repertoires."""

from __future__ import annotations

import itertools

import numpy as np
import pytest

import pyphi
from pyphi.direction import Direction
from pyphi.formalism import _distinctions
from pyphi.models.distinctions import UnresolvedDistinctions
from pyphi.relations import AnalyticalRelations
from pyphi.scope import AxisScope
from pyphi.scope import CESScope
from pyphi.scope import enumerate_scoped_mechanisms
from pyphi.substrate_generator import random_substrate
from pyphi.utils import powerset
from test.conftest import IIT_4_CONFIG
from test.example_substrates import noisy_copy_grid
from test.example_substrates import noisy_copy_ring
from test.golden.scale import scale_case


def _assert_equal_after_renumbering(distinctions, units, others, other_units):
    """``units`` in one network correspond to ``other_units`` in another one."""

    def positions(d, units):
        parts = (d.mechanism, d.cause.purview, d.effect.purview)
        return [[units.index(u) for u in part] for part in parts]

    assert [positions(d, units) for d in distinctions] == [
        positions(d, other_units) for d in others
    ]
    assert [d.phi for d in distinctions] == pytest.approx(
        [d.phi for d in others], rel=1e-12
    )


class TestCESScopeHelpers:
    def test_top_level_exports(self):
        assert pyphi.CESScope is CESScope
        assert pyphi.AxisScope is AxisScope

    def test_up_to_order_and_summary(self):
        sc = CESScope.up_to_order(2)
        assert sc == CESScope(mechanisms=AxisScope(max_order=2))
        assert not sc.is_unconstrained
        assert sc.purviews_unconstrained
        assert sc.summary() == "|M| ≤ 2"

        sc_both = CESScope.up_to_order(2, max_purview_order=4, min_mechanism_order=2)
        assert not sc_both.purviews_unconstrained
        assert "|M| = 2" in sc_both.summary()
        assert "|Z| ≤ 4" in sc_both.summary()

        assert CESScope().is_unconstrained
        assert CESScope().summary() == "unconstrained"

    def test_sizes_that_allow_nothing_are_refused(self):
        with pytest.raises(ValueError, match="at least 1"):
            AxisScope(max_order=-1)
        with pytest.raises(ValueError, match="at least 1"):
            CESScope.from_dict({"mechanisms": {"min_order": 0}})
        with pytest.raises(ValueError, match="at least 1"):
            CESScope.up_to_order(2, max_purview_order=0)
        with pytest.raises(ValueError, match="min_mechanism_order"):
            CESScope.up_to_order(2, min_mechanism_order=3)

    @pytest.mark.parametrize("limit", [3, 0, [], "AB"])
    def test_a_limit_that_is_not_a_dictionary_is_refused(self, limit):
        with pytest.raises(ValueError, match=r"scope\['mechanisms'\] must be a dict"):
            CESScope.from_dict({"mechanisms": limit})


class TestConnectedMechanismEnumeration:
    def test_exact_no_valid_mechanism_missed_on_random_graphs(self):
        rng = np.random.default_rng(42)
        with pyphi.config.override(validate_connectivity=False):
            for _ in range(25):
                n = int(rng.integers(4, 7))
                cm = (rng.random((n, n)) < float(rng.uniform(0.15, 0.55))).astype(int)
                tpm = rng.uniform(0.1, 0.9, size=(1 << n, n))
                sys_obj = pyphi.System(pyphi.Substrate(tpm, cm=cm), (0,) * n)
                for max_ord in (1, 2, 3, n):
                    scope = CESScope.up_to_order(max_ord)
                    got = set(enumerate_scoped_mechanisms(sys_obj, scope))
                    for k in range(1, max_ord + 1):
                        for mech in itertools.combinations(range(n), k):
                            if sys_obj.potential_purviews(
                                Direction.CAUSE, mech
                            ) and sys_obj.potential_purviews(Direction.EFFECT, mech):
                                assert mech in got

                # Single-direction and containing/within filters
                sc_cw = CESScope(
                    mechanisms=AxisScope(
                        min_order=2, max_order=3, containing=(0,), within=(0, 1, 2, 3)
                    )
                )
                got_cw = set(
                    enumerate_scoped_mechanisms(
                        sys_obj, sc_cw, directions=(Direction.CAUSE,)
                    )
                )
                for k in (2, 3):
                    for mech in itertools.combinations((0, 1, 2, 3), k):
                        if 0 in mech and sys_obj.potential_purviews(
                            Direction.CAUSE, mech
                        ):
                            assert mech in got_cw

    def test_only_mechanisms_with_linked_inputs_and_outputs_are_kept(self):
        nx = pytest.importorskip("networkx")

        def linked(mechanism, connections):
            """Whether shared inputs or outputs join the units, one with the next."""
            links = [
                (unit, ("shared", other))
                for unit in mechanism
                for other in np.flatnonzero(connections[unit])
            ]
            graph = nx.Graph(links)
            return set(mechanism) <= set(graph) and nx.is_connected(graph)

        rng = np.random.default_rng(1)
        one_way = 0
        for _ in range(20):
            cm = (rng.random((5, 5)) < 0.35).astype(int)
            system = pyphi.System(random_substrate(5, seed=0, cm=cm), (0,) * 5)
            by_outputs, by_inputs = (
                [m for m in powerset(range(5), nonempty=True) if linked(m, connections)]
                for connections in (cm, cm.T)
            )
            both = tuple(m for m in by_outputs if m in by_inputs)
            assert enumerate_scoped_mechanisms(system, CESScope()) == both
            one_way += len(by_outputs) + len(by_inputs) - 2 * len(both)
        assert one_way > 0

    @pytest.mark.parametrize("formalism", ["IIT_3_0", "IIT_4_0_2026"])
    def test_all_distinctions_are_those_of_every_set_of_units(self, formalism):
        rng = np.random.default_rng(0)
        subsets = tuple(powerset(range(4), nonempty=True))
        left_out = 0
        with pyphi.conf.presets.use(formalism):
            for density in (0.25, 0.4, 0.6):
                cm = (rng.random((4, 4)) < density).astype(int)
                system = pyphi.System(random_substrate(4, seed=0, cm=cm), (0,) * 4)
                expected = tuple(filter(None, map(system.distinction, subsets)))
                assert tuple(system.all_distinctions()) == expected
                assert expected
                candidates = enumerate_scoped_mechanisms(system, CESScope())
                left_out += len(subsets) - len(candidates)
        assert left_out > 0

    def test_all_distinctions_of_a_large_sparse_network(self):
        """Only single units of a ring of copies share an input and an output."""
        copies, inputs = [np.eye(2)] * 64, [((i - 1) % 64,) for i in range(64)]
        ring = pyphi.Substrate.from_factors(copies, inputs)
        found = pyphi.System(ring, (0,) * 64).all_distinctions()
        assert found.mechanisms == tuple((i,) for i in range(64))


class TestScopedAnalyzeAPI:
    @pytest.mark.parametrize("mode", ["ANALYTICAL", "CONCRETE"])
    def test_explicit_is_a_set_after_label_resolution(self, mode):
        sub = pyphi.examples.iit4_2023_fig1a_substrate()
        state = (0, 1, 1)
        with pyphi.config.override(
            **pyphi.conf.presets.iit4_2026,
            relation_computation=mode,
            progress_bars=False,
        ):
            full = pyphi.analyze(sub, state)
            requested = full.distinctions.mechanisms
            once = CESScope(mechanisms=AxisScope(explicit=requested))
            repeated = CESScope(
                mechanisms=AxisScope(explicit=requested * 2 + (("A",), (1, 0)))
            )
            scoped = pyphi.analyze(sub, state, scope=repeated)
            assert scoped.ces.scope == once
            assert scoped.distinctions == full.distinctions
            assert scoped.big_phi == pytest.approx(full.big_phi)
            assert pyphi.estimate_analysis(
                sub, scope=repeated
            ) == pyphi.estimate_analysis(sub, scope=once)

    def test_estimate_resolves_labels_on_both_axes(self):
        sub = pyphi.examples.iit4_2023_fig1a_substrate()

        def estimate(unit):
            axis = AxisScope(within=(unit,))
            return pyphi.estimate_analysis(
                sub, scope=CESScope(mechanisms=axis, cause_purviews=axis)
            )

        with pyphi.config.override(**pyphi.conf.presets.iit4_2026):
            assert estimate("A") == estimate(0)
            by_name = CESScope(mechanisms=AxisScope(explicit=(("A",), (0,))))
            assert set(pyphi.cost.mechanism_workloads(sub, scope=by_name)) == {(0,)}
            with pytest.raises(ValueError, match="unknown unit labels"):
                estimate("absent")

    def test_explicit_mechanism_workload_skips_the_powerset(self):
        sub, _ = noisy_copy_ring(5)
        whole = sub.unit_indices
        cap = AxisScope(max_order=1)
        scope = CESScope(
            mechanisms=AxisScope(explicit=(whole, tuple(reversed(whole)), (0,))),
            cause_purviews=cap,
            effect_purviews=cap,
        )
        # Allow two mechanisms and up to five purviews per direction each.
        # Walking every nonempty subset would require 31 mechanisms alone.
        with pyphi.config.override(**pyphi.conf.presets.iit4_2026):
            plan = pyphi.cost.mechanism_workloads(sub, scope=scope, limit=22)
            assert tuple(plan) == ((0,), whole)
            assert plan[(0,)].seconds > 0
            assert plan == pyphi.cost.mechanism_workloads(sub, scope=scope)
            with pytest.raises(ValueError, match="exceeded limit"):
                pyphi.cost.mechanism_workloads(sub, scope=scope, limit=1)

    def test_explicit_purviews_skip_unrequested_subsets(self):
        sub, _ = noisy_copy_ring(5)
        # Only (0, 1, 4) is reachable from 0. Check repetitions, the empty
        # set and a purview outside the neighborhood in both directions. The
        # limits are far below the 31 subsets in each direction.
        nearby = (0, 1, 4)
        axis = AxisScope(explicit=(nearby, (1, 0, 4), (), (2,)))
        scope = CESScope(
            mechanisms=AxisScope(explicit=((0,),)),
            cause_purviews=axis,
            effect_purviews=axis,
        )
        with pyphi.config.override(**pyphi.conf.presets.iit4_2026):
            estimate = pyphi.estimate_analysis(
                sub, scope=scope, compute="distinctions", limit=6
            )
            assert not estimate.walk_capped
            assert estimate.purview_evaluations == 2
            plan = pyphi.cost.mechanism_workloads(sub, scope=scope, limit=6)
            assert plan[(0,)].max_repertoire_cells == 8
            assert plan[(0,)].seconds == pytest.approx(estimate.distinction_seconds)

    def test_scoped_iit4_exact_subset_and_lower_bound(self):
        sub, state = noisy_copy_ring(5, eps=0.02)
        with pyphi.config.override(**pyphi.conf.presets.iit4_2026, progress_bars=False):
            full = pyphi.analyze(sub, state)
            scope = CESScope.up_to_order(2)
            scoped = pyphi.analyze(sub, state, scope=scope)

        assert scoped.ces.scope == scope
        assert full.ces.scope is None
        assert scoped.ces != full.ces
        assert {d.mechanism for d in scoped.distinctions} == {
            d.mechanism for d in full.distinctions if len(d.mechanism) <= 2
        }
        assert scoped.big_phi <= full.big_phi + 1e-9
        assert "Φ (scoped LB)" in str(scoped.ces)
        assert "|M| ≤ 2" in str(scoped.ces)
        findings = {f.kind: f for f in scoped.explain().findings}
        assert findings["big_phi"].label == "Structure Φ (certified lower bound)"
        assert "Structure Φ" in [f.label for f in full.explain().findings]
        assert "scope" in findings
        assert scoped.ces.big_phi_is_lower_bound
        assert dict(findings["scope"].detail)["certified_lower_bound"] is True

        # Congruent distinctions shortcut matches ces distinctions
        with pyphi.config.override(**pyphi.conf.presets.iit4_2026, progress_bars=False):
            dists = pyphi.analyze(sub, state, compute="distinctions", scope=scope)
        assert dists == scoped.distinctions

        # Serialization JSON + msgpack round-trip preserves scope
        for fmt in ("json", "msgpack"):
            loaded = pyphi.serialize.loads(
                pyphi.serialize.dumps(scoped.ces, format=fmt), format=fmt
            )
            assert loaded == scoped.ces
            assert loaded.scope == scope

        # Relabeling preserves remapped scope
        label_scope = CESScope(mechanisms=AxisScope(within=(0, 1, 2), max_order=2))
        with pyphi.config.override(**pyphi.conf.presets.iit4_2026, progress_bars=False):
            within_ces = pyphi.analyze(sub, state, compute="ces", scope=label_scope)
        perm = {0: 4, 1: 3, 2: 2, 3: 1, 4: 0}
        relabeled = within_ces.relabel(perm)
        assert relabeled.scope.mechanisms.within == (2, 3, 4)
        assert relabeled.distinctions.scope == relabeled.scope

    def test_scope_evidence_matches_across_table_summary_and_plot(self):
        from pyphi.mcp._summaries import result_summary

        sub, state = noisy_copy_ring(3, eps=0.02)
        scope = CESScope.up_to_order(1)
        with pyphi.config.override(**pyphi.conf.presets.iit4_2026, progress_bars=False):
            result = pyphi.analyze(sub, state, scope=scope)

        with pyphi.config.override(precision=5):
            row = result.to_pandas().iloc[0]
            summary = result_summary(result)
        for field in (
            "scope",
            "system_fingerprint",
            "precision",
            "mip_search",
            "reading_status",
            "composition_certified",
            "big_phi_is_lower_bound",
        ):
            assert summary[field] == row[field]
        assert row["scope"] == scope.summary()
        assert row["big_phi_is_lower_bound"]
        assert summary["big_phi"] == result.big_phi
        assert summary["system_phi"] == result.phi
        pytest.importorskip("plotly")
        title = result.ces.plot().layout.title.text
        assert scope.summary() in title and "Φ is a lower bound" in title

    @pytest.mark.parametrize("preset", ["iit3", "iit4_2023", "iit4_2026"])
    def test_scope_survives_reusing_distinctions(self, preset):
        from pyphi.models.quality import reading_quality

        sub = pyphi.examples.basic_substrate()
        scope = CESScope.up_to_order(1, max_purview_order=1)
        with pyphi.config.override(**getattr(pyphi.conf.presets, preset)):
            system = pyphi.System(sub, (1, 1, 0))
            direct = system.ces(scope=scope)
            for bag in (
                system.all_distinctions(scope=scope),
                system.distinctions(scope=scope),
                direct.distinctions,
            ):
                assert bag.scope == scope
                assert reading_quality(bag)["scope"] == scope.summary()
                for fmt in ("json", "msgpack"):
                    saved = pyphi.serialize.dumps(bag, format=fmt)
                    loaded = pyphi.serialize.loads(saved, format=fmt)
                    assert loaded.scope == scope
                    reused = system.ces(sia=direct.sia, distinctions=loaded)
                    assert reused.scope == reused.distinctions.scope == scope
                    assert reused.distinctions == direct.distinctions
                    assert not reused.big_phi_is_lower_bound

    def test_reuse_cannot_certify_a_different_substrate(self):
        scope = CESScope.up_to_order(1)
        state = (1, 1, 0)
        with pyphi.config.override(**pyphi.conf.presets.iit4_2026):
            source = pyphi.System(pyphi.examples.basic_substrate(), state)
            # Same units, state and readings. Adding noise decreases full Φ.
            tpm = source.substrate.tpm
            noisy = pyphi.Substrate.from_factors(
                [0.25 + tpm.compact_factor(i) / 2 for i in range(3)],
                parents=[tpm.parents(i) for i in range(3)],
            )
            target = pyphi.System(noisy, state)
            original = source.ces(scope=scope)
            assert original.big_phi_is_lower_bound
            assert original.big_phi > target.ces().big_phi
            for allow in (False, True):
                with pytest.raises(ValueError, match="different dynamics"):
                    target.ces(
                        distinctions=original.distinctions, allow_unverified=allow
                    )
            reused = source.ces(distinctions=original.distinctions)
            assert (
                reused.distinctions.resolution_method
                == original.distinctions.resolution_method
            )
            assert reused.scope == scope
            assert not reused.big_phi_is_lower_bound
            assert "Φ (scoped)" in str(reused)
            for fmt in ("json", "msgpack"):
                for ces in (original, reused):
                    data = pyphi.serialize.dumps(ces, format=fmt)
                    loaded = pyphi.serialize.loads(data, format=fmt)
                    assert loaded.scope == loaded.distinctions.scope == scope
                    assert (
                        loaded.distinctions.resolution_method
                        == ces.distinctions.resolution_method
                    )
                    assert loaded.big_phi_is_lower_bound == ces.big_phi_is_lower_bound

    def test_filter_preserves_purview_limits_and_narrows_mechanisms(self):
        with pyphi.config.override(**pyphi.conf.presets.iit4_2026):
            system = pyphi.System(pyphi.examples.basic_substrate(), (1, 1, 0))
            axis = AxisScope(max_order=1)
            scope = CESScope(cause_purviews=axis)
            bag = system.all_distinctions(scope=scope)
            assert len(bag) > 1
            assert bag[:].scope == scope
            for part in (bag[:1], bag.filter(lambda d: d == bag[0]), bag[:0]):
                expected = CESScope(
                    mechanisms=AxisScope(explicit=part.mechanisms), cause_purviews=axis
                )
                assert system.ces(distinctions=part).scope == expected
            assert system.all_distinctions(scope=CESScope()).scope is None

    def test_view_members_retain_their_selection_on_reuse(self):
        with pyphi.config.override(**pyphi.conf.presets.iit4_2026):
            system = pyphi.System(pyphi.examples.basic_substrate(), (1, 1, 0))
            ces = system.ces(scope=CESScope(cause_purviews=AxisScope(max_order=2)))
            assert len(ces) > 2
            part = ces.distinctions[:2]
            for view in (ces.fold, ces.induce):
                selected = view(reversed(part))
                assert selected == view(part)
                assert selected.distinctions.scope == part.scope
                reused = system.ces(distinctions=selected.distinctions)
                assert reused.scope == part.scope
                assert not reused.big_phi_is_lower_bound

    def test_purview_capped_scope_and_cap_table(self):
        sub, state = noisy_copy_ring(5, eps=0.02)
        scope = CESScope(
            mechanisms=AxisScope(max_order=2),
            max_purview_order_by_mechanism_order=((1, 1), (2, 2)),
        )
        with pyphi.config.override(**pyphi.conf.presets.iit4_2026, progress_bars=False):
            ces = pyphi.analyze(sub, state, compute="ces", scope=scope)
        assert ces.scope == scope
        assert all(len(d.mechanism) <= 2 for d in ces.distinctions)
        for d in ces.distinctions:
            cap = 1 if len(d.mechanism) == 1 else 2
            assert len(d.cause.purview) <= cap
            assert len(d.effect.purview) <= cap
        assert "Φ (scoped)" in str(ces)
        findings = {f.kind: f for f in ces.explain().findings}
        assert findings["big_phi"].label == "Structure Φ (scoped)"
        assert dict(findings["scope"].detail)["certified_lower_bound"] is False

    def test_scoped_iit3(self):
        sub = pyphi.examples.basic_substrate()
        state = (1, 0, 0)
        scope = CESScope.up_to_order(1)
        with pyphi.config.override(**pyphi.conf.presets.iit3, progress_bars=False):
            ces = pyphi.analyze(sub, state, compute="ces", scope=scope)
        assert ces.scope == scope
        assert all(len(d.mechanism) == 1 for d in ces.distinctions)

    def test_scope_validation_errors(self):
        sub = pyphi.examples.basic_substrate()
        state = (1, 0, 0)
        scope = CESScope.up_to_order(1)
        with pytest.raises(TypeError, match="CESScope"):
            pyphi.analyze(sub, state, scope={"max_order": 1})
        with pytest.raises(ValueError, match="compute='sia'"):
            pyphi.analyze(sub, state, compute="sia", scope=scope)
        with pytest.raises(ValueError, match="grains"):
            pyphi.analyze(sub, state, grains=True, scope=scope)
        with pytest.raises(ValueError, match="function"):
            pyphi.analyze(sub, state, compute=lambda s: s.sia(), scope=scope)

    def test_scope_applies_explicit_purviews_to_each_direction(self):
        axis = AxisScope(explicit=(("C",), (2,)))
        scope = CESScope(
            mechanisms=AxisScope(max_order=2),
            cause_purviews=axis,
            effect_purviews=axis,
        )
        with IIT_4_CONFIG:
            system = pyphi.System(pyphi.examples.basic_substrate(), (1, 1, 0))
            found = system.all_distinctions(scope=scope)
        assert found.mechanisms == ((0, 1),)
        assert all(side.purview == (2,) for side in found.flat)

    def test_mcp_analyze_with_scope(self):
        pytest.importorskip("mcp")
        from pyphi.mcp import server

        server.substrates.reset()
        server.results.reset()
        handle = server.load_example("basic")["handle"]
        full = server.analyze(handle, [1, 0, 0], compute="ces")
        scoped = server.analyze(
            handle,
            [1, 0, 0],
            compute="ces",
            scope={"mechanisms": {"max_order": 1}},
        )
        assert scoped["result_ref"] != full["result_ref"]
        assert scoped["summary"]["scope"] == "|M| ≤ 1"
        assert (
            scoped["summary"]["num_distinctions"] <= full["summary"]["num_distinctions"]
        )


class TestPast64UnitsPartialPhiStructure:
    def test_each_unit_of_a_copy_ring_specifies_its_two_neighbors(self):
        """64 units, each a copy of the one before it."""
        distinctions = scale_case("compact_scope")()
        assert [
            (d.mechanism, d.cause.purview, d.effect.purview, d.phi) for d in distinctions
        ] == [((i,), ((i - 1) % 64,), ((i + 1) % 64,), 1.0) for i in range(64)]

    def test_a_ring_of_70_units_has_the_structure_of_a_ring_of_8(self):
        """Each unit depends only on its neighbors, however long the ring."""
        units, short_units = (62, 63, 64, 65), (0, 1, 2, 3)
        scope, short_scope = (
            CESScope(mechanisms=AxisScope(max_order=2, within=within))
            for within in (units, short_units)
        )
        sub, state = noisy_copy_ring(70)
        with pyphi.config.override(
            **pyphi.conf.presets.iit4_2026, parallel=False, progress_bars=False
        ):
            short = pyphi.analyze(*noisy_copy_ring(8), scope=short_scope)
            distinctions = pyphi.analyze(sub, state, compute="distinctions", scope=scope)
            with pyphi.config.override(mip_search="UPPER_BOUND"):
                res = pyphi.analyze(sub, state, scope=scope)
        assert len(distinctions) == 9
        _assert_equal_after_renumbering(
            distinctions, units, short.distinctions, short_units
        )
        assert res.distinctions == distinctions
        assert res.big_phi == pytest.approx(short.big_phi, rel=1e-12)
        assert res.phi > 0
        assert res.sia.specified_state_certified is True
        assert res.ces.scope == scope
        # A repertoire with 70 axes makes a table, and the structure can be saved.
        specified = distinctions[0].cause.specified_state
        assert len(specified.to_pandas()) == 2 * 2 ** len(specified.purview)
        assert pyphi.serialize.loads(pyphi.serialize.dumps(res.ces)) == res.ces

    def test_a_grid_of_81_units_has_the_corner_of_a_grid_of_25(self):
        def corner(n):
            """The four units in the last corner and their distinctions."""
            sub, state = noisy_copy_grid(n)
            last = n**2 - 1
            units = (last - n - 1, last - n, last - 1, last)
            scope = CESScope(mechanisms=AxisScope(max_order=2, within=units))
            with pyphi.config.override(
                **pyphi.conf.presets.iit4_2026, parallel=False, progress_bars=False
            ):
                return units, pyphi.System(sub, state).all_distinctions(scope=scope)

        units, distinctions = corner(9)
        small_units, small = corner(5)
        assert len(distinctions) == 10
        _assert_equal_after_renumbering(distinctions, units, small, small_units)
        relations, small_relations = map(AnalyticalRelations, (distinctions, small))
        assert relations.num_relations() == small_relations.num_relations() > 0
        assert relations.sum_phi() == pytest.approx(small_relations.sum_phi(), rel=1e-12)

    def test_direct_find_mip_and_small_parallel_scope_past_64_units(self):
        sub, state = noisy_copy_ring(70)
        sys_obj = pyphi.System(sub, state)
        with pyphi.config.override(**pyphi.conf.presets.iit4_2026, progress_bars=False):
            ria = sys_obj.find_mip(Direction.CAUSE, (0, 1), (0, 1))
            assert ria.phi > 0
            # Fewer mechanisms than parallel_distinction_evaluation threshold
            # with parallel=True must still take the compact path cleanly.
            sc = CESScope(mechanisms=AxisScope(explicit=((0,), (0, 1))))
            with pyphi.config.override(parallel=True, parallel_workers=2):
                dists = sys_obj.all_distinctions(scope=sc)
        assert len(dists) == 2

    def test_compact_subset_sia_and_ces_past_63_units_matches_small_oracle(self):
        rng = np.random.default_rng(123)
        ks = (2, 3, 2, 2, 3)
        parents = [(0, 1, 3), (0, 1, 2, 4), (1, 2, 3), (2, 3, 4), (0, 3, 4)]
        factors = [
            rng.dirichlet(np.ones(ks[u]), size=tuple(ks[p] for p in ps))
            for u, ps in enumerate(parents)
        ]
        sub5 = pyphi.Substrate.from_factors(factors, parents)
        state5 = (1, 2, 0, 1, 1)
        subset = (0, 1, 2)

        # Embed sub5 into a 70u substrate and verify exact parity of full
        # analyze() (SIA + CES + relations) under both background conventions
        # and both MIP search modes.
        pad_f = [np.array([[0.8, 0.2], [0.2, 0.8]]) for _ in range(65)]
        pad_p = [(5 + i,) for i in range(65)]
        sub70 = pyphi.Substrate.from_factors(factors + pad_f, parents + pad_p)
        state70 = state5 + (0,) * 65
        for bg_conv in ("CAUSAL_MARGINALIZATION", "CONDITION_CURRENT_STATE"):
            for mip_mode in ("EXACT", "UPPER_BOUND"):
                with pyphi.config.override(
                    **pyphi.conf.presets.iit4_2026,
                    background_conditioning=bg_conv,
                    mip_search=mip_mode,
                    progress_bars=False,
                ):
                    r5 = pyphi.analyze(sub5, state5, subset=subset)
                    r70 = pyphi.analyze(sub70, state70, subset=subset)
                assert abs(r5.phi - r70.phi) < 1e-12
                assert abs(r5.big_phi - r70.big_phi) < 1e-12
                assert len(r5.distinctions) == len(r70.distinctions)

        # Indices > 63 (e.g. (65, 66, 67)) on a 70u ring match (0, 1, 2).
        ring70, ring_state = noisy_copy_ring(70, eps=0.05)
        with pyphi.config.override(**pyphi.conf.presets.iit4_2026, progress_bars=False):
            r_low = pyphi.analyze(ring70, ring_state, subset=(0, 1, 2))
            r_high = pyphi.analyze(ring70, ring_state, subset=(65, 66, 67))
        assert abs(r_low.phi - r_high.phi) < 1e-12
        assert abs(r_low.big_phi - r_high.big_phi) < 1e-12


def _tied_structure_and_scope():
    bits = (np.arange(16)[:, None] >> np.arange(4)) % 2
    local_count = bits + np.roll(bits, 1, axis=1) + np.roll(bits, -1, axis=1)
    sub = pyphi.Substrate(np.array([20, 22, 23, 25])[local_count] / 32)
    mechanisms = tuple(
        units
        for r in range(1, 5)
        for units in itertools.combinations(range(4), r)
        if units != (0, 3)
    )
    scope = CESScope(mechanisms=AxisScope(explicit=mechanisms))
    return sub, scope


def test_exact_resolution_alone_does_not_certify_a_scoped_lower_bound():
    sub, scope = _tied_structure_and_scope()
    with pyphi.config.override(
        **pyphi.conf.presets.iit4_2026, progress_bars=False, parallel=False
    ):
        full = pyphi.analyze(sub, (0,) * 4)
        part = pyphi.analyze(sub, (0,) * 4, scope=scope)
    assert (
        full.distinctions.resolution_method
        == part.distinctions.resolution_method
        == "exact"
    )
    assert full.big_phi == pytest.approx(10.66552880026477, rel=1e-13)
    assert part.big_phi == pytest.approx(10.034869755990204, rel=1e-13)
    assert "Exact joint search" in str(full)
    assert not part.ces.big_phi_is_lower_bound
    for fmt in ("json", "msgpack"):
        copy = pyphi.serialize.loads(
            pyphi.serialize.dumps(part.ces, format=fmt), format=fmt
        )
        assert copy.distinctions.resolution_method == "exact"
        assert copy.distinctions.composition == part.distinctions.composition
        assert not copy.big_phi_is_lower_bound


def test_greedy_structure_can_fall_below_a_subset_without_duplicate_mechanisms(
    monkeypatch,
):
    """A scoped result may exceed a full result under greedy resolution."""
    from pyphi.models import _composition
    from pyphi.warnings import PyPhiWarning

    sub, scope = _tied_structure_and_scope()
    monkeypatch.setattr(_composition, "_MAX_WORK", 0)
    with pyphi.config.override(
        **pyphi.conf.presets.iit4_2026, progress_bars=False, parallel=False
    ):
        from pyphi.condensation import composition_score
        from pyphi.exceptions import UnresolvedCompositionError

        with pytest.raises(UnresolvedCompositionError) as err:
            pyphi.analyze(sub, (0,) * 4)
        assert err.value.distinctions.composition.status == "uncertified"
        with (
            pyphi.config.override(allow_greedy_composition=True),
            pytest.warns(PyPhiWarning, match="reached its limit"),
        ):
            full = pyphi.analyze(sub, (0,) * 4)
            with pytest.raises(UnresolvedCompositionError):
                composition_score(full.ces)
        with (
            pyphi.config.override(allow_greedy_composition=True),
            pytest.warns(PyPhiWarning, match="reached its limit"),
        ):
            part = pyphi.analyze(sub, (0,) * 4, scope=scope)

    assert part.sia.system_state == full.sia.system_state
    assert part.big_phi > full.big_phi
    assert part.distinctions.resolution_method == "greedy"
    assert not part.ces.big_phi_is_lower_bound
    assert "Greedy" in str(full)
    assert "scoped LB" not in str(part)
    evidence = full.distinctions.composition
    assert evidence.search_nodes == evidence.search_work == 0
    assert evidence.gap_upper_bound >= part.big_phi - full.big_phi > 0
    row = full.to_pandas().iloc[0]
    assert row.reading_status == "uncertified"
    assert row.composition_gap_upper_bound == evidence.gap_upper_bound
    assert row.composition_search_nodes == row.composition_search_work == 0
    for fmt in ("json", "msgpack"):
        copy = pyphi.serialize.loads(
            pyphi.serialize.dumps(part.ces, format=fmt), format=fmt
        )
        assert copy.distinctions.resolution_method == "greedy"
        assert copy.distinctions.composition == part.distinctions.composition
        assert not copy.big_phi_is_lower_bound


def test_analyze_all_distinctions_of_a_high_treewidth_grid(monkeypatch):
    """All distinctions can be computed where the specified state cannot."""
    # Too wide for the exact search for the state that the system specifies.
    grid, state = noisy_copy_grid(12)
    patch_scope = pyphi.CESScope(mechanisms=pyphi.AxisScope(explicit=((0,), (0, 1))))

    with pyphi.config.override(**pyphi.iit4_2026, progress_bars=False):
        expected = pyphi.System(grid, state).all_distinctions(scope=patch_scope)
        got = pyphi.analyze(grid, state, compute="all_distinctions", scope=patch_scope)
        assert isinstance(got, UnresolvedDistinctions)
        assert got == expected
        assert len(got) > 0

        traj = pyphi.analyze_trajectory(
            grid,
            [state],
            compute="all_distinctions",
            scope=patch_scope,
            parallel=False,
        )
        assert traj[0] == expected
        assert traj.df.loc[0, "congruence"] == "unresolved"

        sw = pyphi.sweep(
            grid,
            states=[state],
            compute="all_distinctions",
            scope=patch_scope,
            parallel=False,
        )
        assert sw[0] == expected
        assert sw.df.loc[0, "congruence"] == "unresolved"

        # Those of the structure fail before any distinction is evaluated.
        calls = 0
        orig = _distinctions.compute_distinctions

        def spy(*args, **kwargs):
            nonlocal calls
            calls += 1
            return orig(*args, **kwargs)

        monkeypatch.setattr(_distinctions, "compute_distinctions", spy)
        with pytest.raises(ValueError, match=r"these 144 units.*all_distinctions"):
            pyphi.analyze(grid, state, compute="distinctions", scope=patch_scope)
        assert calls == 0
