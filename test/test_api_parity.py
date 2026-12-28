"""Tests for public API consistency and parity across PyPhi 2.0 objects."""

from __future__ import annotations

import numpy as np
import pytest

import pyphi
from pyphi import Direction
from pyphi import actual
from pyphi import examples
from pyphi import macro
from pyphi import matching
from pyphi import models
from pyphi import relations
from pyphi import substrate_generator
from pyphi.conf import config


class TestTransitionLabelParity:
    """Transition repertoire/probability/ratio methods coerce unit labels cleanly."""

    @pytest.fixture
    def transition(self):
        sub = examples.basic_substrate()
        s0 = (1, 0, 0)
        s1 = sub.simulate(s0, 2, seed=0)[1]
        return pyphi.Transition(sub, s0, s1, (0, 1, 2), (0, 1, 2))

    def test_size_matches_len(self, transition):
        assert transition.size == len(transition) == 3

    def test_repertoire_methods_accept_labels(self, transition):
        assert np.allclose(
            transition.cause_repertoire(("C",), ("A", "B")),
            transition.cause_repertoire((2,), (0, 1)),
        )
        assert np.allclose(
            transition.effect_repertoire(("A",), ("B", "C")),
            transition.effect_repertoire((0,), (1, 2)),
        )
        assert np.allclose(
            transition.repertoire(Direction.CAUSE, ("C",), ("A",)),
            transition.repertoire(Direction.CAUSE, (2,), (0,)),
        )
        assert np.allclose(
            transition.unconstrained_cause_repertoire(("A", "B")),
            transition.unconstrained_cause_repertoire((0, 1)),
        )
        assert np.allclose(
            transition.unconstrained_effect_repertoire(("B", "C")),
            transition.unconstrained_effect_repertoire((1, 2)),
        )

    def test_state_probability_coerces_labels_without_silent_wrong_answer(
        self, transition
    ):
        # Asymmetric repertoire: (1, 0) has p=0.5, (0, 0) has p=0.0.
        # Before the fix, passing ('A', 'B') silently indexed (0, 0) -> 0.0.
        rep = transition.cause_repertoire((2,), (0, 1))
        expected = transition.state_probability(Direction.CAUSE, rep, (0, 1))
        got = transition.state_probability(Direction.CAUSE, rep, ("A", "B"))
        assert expected == pytest.approx(0.5)
        assert got == pytest.approx(expected)

    def test_probability_and_ratio_accept_labels(self, transition):
        assert transition.probability(
            Direction.CAUSE, ("C",), ("A", "B")
        ) == pytest.approx(transition.probability(Direction.CAUSE, (2,), (0, 1)))
        assert transition.unconstrained_probability(
            Direction.CAUSE, ("A", "B")
        ) == pytest.approx(transition.unconstrained_probability(Direction.CAUSE, (0, 1)))
        assert transition.cause_ratio(("C",), ("A", "B")) == pytest.approx(
            transition.cause_ratio((2,), (0, 1))
        )
        assert transition.effect_ratio(("A",), ("B", "C")) == pytest.approx(
            transition.effect_ratio((0,), (1, 2))
        )

    def test_one_shot_iterators_match_tuples(self, transition):
        assert transition.probability(
            Direction.CAUSE, iter(("C",)), iter(("A", "B"))
        ) == pytest.approx(0.5)
        assert transition.probability(
            Direction.EFFECT, iter(("A",)), iter(("B", "C"))
        ) == pytest.approx(transition.probability(Direction.EFFECT, (0,), (1, 2)))
        assert transition.unconstrained_probability(
            Direction.CAUSE, iter(("A", "B"))
        ) == pytest.approx(transition.unconstrained_probability(Direction.CAUSE, (0, 1)))
        assert transition.cause_ratio(iter(("C",)), iter(("A", "B"))) == pytest.approx(
            transition.cause_ratio((2,), (0, 1))
        )
        assert transition.effect_ratio(iter(("A",)), iter(("B", "C"))) == pytest.approx(
            transition.effect_ratio((0,), (1, 2))
        )

    @pytest.mark.parametrize("index", [-1, 99])
    @pytest.mark.parametrize("as_units", [tuple, list, iter])
    def test_state_probability_rejects_invalid_units(self, transition, index, as_units):
        rep = transition.cause_repertoire((2,), (0, 1))
        with pytest.raises(ValueError, match="out of range"):
            transition.state_probability(Direction.CAUSE, rep, as_units([index]))


class TestMiceDistinctionSiaAndPhiFoldParity:
    """MICE __bool__/signed_phi, Direction indexing, PhiFold.plot, Relations."""

    def test_mice_bool_and_signed_phi_forwarding(self):
        sub = examples.basic_substrate()
        with config.override(**pyphi.iit4_2026, progress_bars=False):
            sys = pyphi.System(sub, (1, 0, 0))
            zero_mie = sys.mie((0,))
            pos_mic = sys.mic((1,))
            assert zero_mie.phi == 0.0
            assert bool(zero_mie) is False
            assert bool(zero_mie.ria) is False
            assert bool(pos_mic) is True
            assert zero_mie.signed_phi == zero_mie.ria.signed_phi
            assert zero_mie.signed_normalized_phi == zero_mie.ria.signed_normalized_phi
            assert pos_mic.signed_phi == pos_mic.ria.signed_phi
            assert pos_mic.signed_normalized_phi == pos_mic.ria.signed_normalized_phi

    def test_direction_indexing_on_distinction_and_sia(self):
        sub = examples.basic_substrate()
        with config.override(**pyphi.iit4_2026, progress_bars=False):
            analysis = pyphi.analyze(sub, (1, 0, 0))
            d = analysis.ces["B"]
            assert d[Direction.CAUSE] is d.cause
            assert d[Direction.EFFECT] is d.effect
            with pytest.raises(KeyError):
                _ = d["CAUSE"]  # type: ignore[index]
            with pytest.raises(KeyError):
                _ = d[0]  # type: ignore[index]
            with pytest.raises(TypeError):
                iter(d)  # type: ignore[call-overload]

            sia = analysis.sia
            assert sia[Direction.CAUSE] is sia.cause
            assert sia[Direction.EFFECT] is sia.effect
            assert sia.system_state[Direction.CAUSE] is sia.system_state.cause
            with pytest.raises(KeyError):
                _ = sia["CAUSE"]  # type: ignore[index]
            with pytest.raises(KeyError):
                _ = sia[0]  # type: ignore[index]
            with pytest.raises(TypeError):
                iter(sia)  # type: ignore[call-overload]

    def test_phi_fold_plot_and_pyphi_save_error(self, tmp_path):
        sub = examples.basic_substrate()
        with config.override(**pyphi.iit4_2026, progress_bars=False):
            ces = pyphi.analyze(sub, (1, 0, 0)).ces
            fold = ces.fold(["B"])
            ind = ces.induce(["B"])

            # PhiFold.plot() delegates to highlight_phi_fold
            fig = fold.plot()
            assert fig is not None

            # Both .save() and pyphi.save() raise the same helpful NotImplementedError
            for view in (fold, ind):
                with pytest.raises(NotImplementedError, match="parent"):
                    view.save(tmp_path / "view.json")
                with pytest.raises(NotImplementedError, match="parent"):
                    pyphi.save(view, tmp_path / "view.json")

    def test_relations_self_relations_parity(self):
        sub = examples.basic_substrate()
        with config.override(**pyphi.iit4_2026, progress_bars=False):
            ces = pyphi.analyze(sub, (1, 0, 0)).ces
            ar = ces.relations
            cr = ar.materialize()
            nr = relations.NullRelations()
            assert cr.self_relations == tuple(
                sorted(ar.self_relations, key=lambda r: tuple(next(iter(r)).mechanism))
            )
            assert nr.self_relations == ()


class TestActualCausationLookupAndCausalLinkParity:
    """DirectedAccount / Account mechanism lookup and CausalLink labels & diff."""

    @pytest.fixture
    def accounts(self):
        sub = examples.basic_substrate()
        s0 = (1, 0, 0)
        s1 = sub.simulate(s0, 2, seed=0)[1]
        t = pyphi.Transition(sub, s0, s1, (0, 1, 2), (0, 1, 2))
        acc = actual.account(t)
        cause_acc = actual.directed_account(t, Direction.CAUSE)
        effect_acc = actual.directed_account(t, Direction.EFFECT)
        return acc, cause_acc, effect_acc

    def test_directed_account_mechanism_lookup(self, accounts):
        _, cause_acc, _ = accounts
        assert len(cause_acc) >= 2
        link_c = cause_acc["C"]
        assert link_c == cause_acc[(2,)]
        assert link_c == cause_acc[("C",)]
        assert cause_acc.get("C") == link_c
        assert cause_acc.get(("A", "B", "C")) is None
        assert cause_acc.get("Z", "missing") == "missing"
        assert "C" in cause_acc
        assert (2,) in cause_acc
        assert link_c in cause_acc
        assert "Z" not in cause_acc
        assert isinstance(cause_acc[:1], models.DirectedAccount)
        with pytest.raises(KeyError, match="directed account"):
            _ = cause_acc["Z"]

    def test_account_directed_pair_lookup(self, accounts):
        acc, cause_acc, effect_acc = accounts
        assert acc[Direction.CAUSE, "C"] == cause_acc["C"]
        assert acc[Direction.EFFECT, "C"] == effect_acc["C"]
        assert acc.get((Direction.CAUSE, "C")) == cause_acc["C"]
        assert acc.get((Direction.CAUSE, "Z")) is None
        assert (Direction.CAUSE, "C") in acc
        assert (Direction.CAUSE, "Z") not in acc
        assert isinstance(acc[:1], models.Account)
        with pytest.raises(KeyError, match="account"):
            _ = acc[Direction.CAUSE, "Z"]

    def test_causal_link_labels_and_diff(self, accounts):
        _, cause_acc, _ = accounts
        link_a = cause_acc["A"]
        link_c = cause_acc["C"]
        assert link_a.mechanism_label == "A"
        assert link_a.purview_label == "BC"
        assert link_a.ria.mechanism_label == "A"
        assert link_a.ria.purview_label == "BC"
        delta = link_a.diff(link_c)
        assert delta.delta_phi_label == "Δα"
        assert delta.delta_phi == pytest.approx(
            float(link_c.alpha) - float(link_a.alpha)
        )


class TestTpmSystemMatchingGeneratorParity:
    """TPM unit_labels/len/label ops, System ces/distinctions options, matching, generator."""

    def test_tpm_node_labels_len_and_label_ops(self):
        sub = examples.basic_substrate()
        ft = sub.factored_tpm
        jt = sub.joint_tpm()
        assert len(ft) == ft.n_units == 3
        assert len(jt) == jt.n_units == 3
        assert jt.unit_labels == ft.unit_labels == ("A", "B", "C")
        assert ft.condition({"A": 1}) == ft.condition({0: 1})
        assert ft.marginalize_out(["A", "C"]) == ft.marginalize_out([0, 2])
        assert jt.condition({"A": 1}) == jt.condition({0: 1})
        with pytest.raises(ValueError, match="unknown unit label"):
            ft.condition({"Z": 1})
        with pytest.raises(ValueError, match="unknown unit label"):
            jt.condition({"Z": 1})

    def test_system_and_substrate_ces_distinctions_options(self):
        sub = examples.basic_substrate()
        scope = pyphi.CESScope.up_to_order(1)
        with config.override(**pyphi.iit4_2026, progress_bars=False):
            sys = pyphi.System(sub, (1, 0, 0))
            ces_seq = sys.ces(parallel=False, progress=False)
            ces_sub = sub.ces((1, 0, 0), parallel=False, progress=False)
            assert ces_seq == ces_sub

            d_congruent = sys.distinctions(
                congruent=True, scope=scope, parallel=False, progress=False
            )
            d_all = sys.distinctions(scope=scope, parallel=False, progress=False)
            assert len(d_congruent) <= len(d_all)

            # Positional new_purview on expand_repertoire
            rep_c = sys.cause_repertoire((0,), (1,))
            rep_e = sys.effect_repertoire((0,), (1,))
            assert np.allclose(
                sys.expand_repertoire(Direction.CAUSE, rep_c, (1, 2)),
                sys.expand_repertoire(Direction.CAUSE, rep_c, new_purview=(1, 2)),
            )
            assert np.allclose(
                sys.expand_repertoire(Direction.EFFECT, rep_e, (1, 2)),
                sys.expand_repertoire(Direction.EFFECT, rep_e, new_purview=(1, 2)),
            )

    def test_create_substrate_accepts_node_labels_and_legacy_labels(self):
        spec = [
            {"mechanism": "copy", "inputs": (1,), "params": {}},
            {"mechanism": "copy", "inputs": (0,), "params": {}},
        ]
        s_new = substrate_generator.create_substrate(spec, unit_labels=("X", "Y"))
        s_pos = substrate_generator.create_substrate(spec, ("X", "Y"))
        s_old = substrate_generator.create_substrate(spec, labels=("X", "Y"))
        assert tuple(s_new.unit_labels) == ("X", "Y")
        assert tuple(s_pos.unit_labels) == ("X", "Y")
        assert tuple(s_old.unit_labels) == ("X", "Y")
        assert s_new == s_old
        with pytest.raises(TypeError, match="not both"):
            substrate_generator.create_substrate(
                spec, unit_labels=("X", "Y"), labels=("X", "Y")
            )

    def test_matching_accepts_unit_labels(self):
        sub = examples.basic_substrate()
        ps_idx = matching.PerceptualSystem(
            sub, system_indices=(0, 1), sensory_indices=(2,)
        )
        ps_lbl = matching.PerceptualSystem(
            sub, system_indices=("A", "B"), sensory_indices=("C",)
        )
        assert ps_lbl == ps_idx
        ttpm_idx = matching.build_triggered_tpm(
            sub, sensory_indices=(2,), system_indices=(0, 1), tau=1, tau_clamp=1
        )
        ttpm_lbl = matching.build_triggered_tpm(
            sub, sensory_indices=("C",), system_indices=("A", "B"), tau=1, tau_clamp=1
        )
        assert np.allclose(ttpm_lbl.array, ttpm_idx.array)
        assert ttpm_lbl.conditional_probability(("A",), (1,), (0,)) == pytest.approx(
            ttpm_idx.conditional_probability((0,), (1,), (0,))
        )
        with pytest.raises(ValueError, match="strictly increasing"):
            matching.PerceptualSystem(
                sub, system_indices=("B", "A"), sensory_indices=("C",)
            )


class TestBatchResultContainersAndScopeForwarding:
    """Sequence protocol, .df/.results aliases, and scope= across batch workflows."""

    def test_trajectory_sweep_landscape_optimize_macro_containers(self):
        sub = examples.basic_substrate()
        s0 = (1, 0, 0)
        s1 = sub.simulate(s0, 2, seed=0)[1]
        with config.override(**pyphi.iit4_2026, progress_bars=False):
            traj = pyphi.analyze_trajectory(sub, [s0, s1], parallel=False)
            assert len(traj) == 2
            assert list(traj) == list(traj.results)
            assert traj[0] == traj.results[0]
            assert traj.df.equals(traj.to_pandas())

            sw = pyphi.sweep([sub], states=[s0, s1], parallel=False)
            assert len(sw) == 2
            assert list(sw) == sw.results
            assert sw[0] == sw.results[0]

            sec = pyphi.landscape_section(
                lambda _theta: sub, s0, [0.0, 0.5], parallel=False
            )
            assert len(sec) == 2
            assert sec.results is sec.sias
            assert list(sec) == sec.sias
            assert sec[0] == sec.sias[0]

            opt = pyphi.optimize(
                lambda _theta: sub,
                s0,
                [(0.0, 1.0)],
                seed=0,
                popsize=2,
                maxiter=1,
                parallel=False,
            )
            assert opt.df is opt.trajectory
            assert opt.df.equals(opt.to_pandas())

            macro_res = macro.complexes(sub, [s0, s1], parallel=False)
            assert len(macro_res) == len(macro_res.complexes)
            assert list(macro_res) == list(macro_res.complexes)
            if len(macro_res):
                assert macro_res[0] == macro_res.complexes[0]

    def test_scope_forwarding_in_sweep_and_analyze_trajectory(self):
        sub = examples.basic_substrate()
        s0 = (1, 0, 0)
        scope = pyphi.CESScope.up_to_order(1)
        with config.override(**pyphi.iit4_2026, progress_bars=False):
            ref = pyphi.analyze(sub, s0, compute="ces", scope=scope)
            traj = pyphi.analyze_trajectory(
                sub, [s0], compute="ces", scope=scope, parallel=False
            )
            sw = pyphi.sweep(
                [sub], states=[s0], compute="ces", scope=scope, parallel=False
            )
            assert traj[0] == ref
            assert sw[0] == ref

            with pytest.raises(ValueError, match="compute='sia'"):
                pyphi.analyze_trajectory(sub, [s0], compute="sia", scope=scope)
            with pytest.raises(ValueError, match="compute='sia'"):
                pyphi.sweep([sub], states=[s0], compute="sia", scope=scope)
            with pytest.raises(TypeError, match="CESScope"):
                pyphi.sweep([sub], states=[s0], compute="ces", scope="bad")

    def test_iit3_trajectory_with_scope_and_formalism_pinned(self):
        sub = examples.basic_substrate()
        s0 = (1, 0, 0)
        scope = pyphi.CESScope.up_to_order(1)
        with config.override(**pyphi.iit3, progress_bars=False):
            ref = pyphi.analyze(sub, s0, compute="ces", scope=scope)
            sw = pyphi.sweep(
                [sub], states=[s0], compute="ces", scope=scope, parallel=False
            )
            assert sw[0] == ref

    def test_analyze_unfiltered_distinctions_and_high_treewidth_grid(self, monkeypatch):
        """congruent=False unlocks single-call analyze/sweep/trajectory on >63u grids."""
        from pyphi.formalism import _distinctions
        from pyphi.models.distinctions import UnresolvedDistinctions

        # Build a 15x15 (225-unit) 2D grid past the exact system-s* treewidth ceiling.
        rows, cols = 15, 15
        n = rows * cols
        parents: list[tuple[int, ...]] = []
        factors: list[np.ndarray] = []
        for r in range(rows):
            for c in range(cols):
                i = r * cols + c
                ps = tuple(
                    sorted(
                        {
                            i,
                            ((r - 1) % rows) * cols + c,
                            ((r + 1) % rows) * cols + c,
                            r * cols + ((c - 1) % cols),
                            r * cols + ((c + 1) % cols),
                        }
                    )
                )
                k = len(ps)
                self_pos = ps.index(i)
                table = np.zeros((2,) * k + (2,), dtype=float)
                for flat in range(1 << k):
                    bits = tuple((flat >> b) & 1 for b in range(k))
                    nbr_sum = sum(bits[b] for b in range(k) if b != self_pos)
                    p1 = (
                        0.99 - 0.02 * (4 - nbr_sum)
                        if bits[self_pos]
                        else 0.01 + 0.02 * nbr_sum
                    )
                    table[bits] = [1.0 - p1, p1]
                parents.append(ps)
                factors.append(table)
        grid225 = pyphi.Substrate.from_factors(factors, parents=parents)
        state = (1,) * n
        patch_scope = pyphi.CESScope(
            mechanisms=pyphi.AxisScope(max_order=2, within=(0, 1, cols))
        )

        with config.override(**pyphi.iit4_2026, progress_bars=False):
            # Single-call analyze/sweep/trajectory with congruent=False match System.distinctions.
            expected = pyphi.System(grid225, state).distinctions(
                scope=patch_scope, congruent=False
            )
            got = pyphi.analyze(
                grid225,
                state,
                compute="distinctions",
                scope=patch_scope,
                congruent=False,
            )
            assert isinstance(got, UnresolvedDistinctions)
            assert got == expected
            assert len(got) > 0

            traj = pyphi.analyze_trajectory(
                grid225,
                [state],
                compute="distinctions",
                scope=patch_scope,
                congruent=False,
                parallel=False,
            )
            assert traj[0] == expected
            assert traj.df.loc[0, "congruence"] == "unresolved"

            sw = pyphi.sweep(
                grid225,
                states=[state],
                compute="distinctions",
                scope=patch_scope,
                congruent=False,
                parallel=False,
            )
            assert sw[0] == expected
            assert sw.df.loc[0, "congruence"] == "unresolved"

            # Default congruent=True fails fast BEFORE evaluating distinctions.
            calls = 0
            orig = _distinctions.compute_distinctions

            def spy(*args, **kwargs):
                nonlocal calls
                calls += 1
                return orig(*args, **kwargs)

            monkeypatch.setattr(_distinctions, "compute_distinctions", spy)
            with pytest.raises(ValueError, match=r"infeasible.*congruent=False"):
                pyphi.analyze(grid225, state, compute="distinctions", scope=patch_scope)
            assert calls == 0

            # Validation errors for congruent=False with non-distinctions compute or non-bool.
            sub = examples.basic_substrate()
            for bad_compute in (None, "full", "sia", "ces", lambda s: s.sia()):
                with pytest.raises(ValueError, match="congruent=False"):
                    pyphi.analyze(sub, (1, 0, 0), compute=bad_compute, congruent=False)
            with pytest.raises(ValueError, match="congruent=False"):
                pyphi.analyze(sub, (1, 0, 0), grains=True, congruent=False)
            with pytest.raises(ValueError, match="congruent=False"):
                pyphi.sweep(sub, states=[(1, 0, 0)], compute="sia", congruent=False)
            with pytest.raises(ValueError, match="congruent=False"):
                pyphi.analyze_trajectory(
                    sub, [(1, 0, 0)], compute="ces", congruent=False
                )
            with pytest.raises(TypeError, match="bool"):
                pyphi.analyze(
                    sub,
                    (1, 0, 0),
                    compute="distinctions",
                    congruent="no",  # type: ignore[arg-type]
                )
