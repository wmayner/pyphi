"""CES-completeness: is the cause-effect structure a complete substrate invariant?

This module records the Wave-1 confirmation experiment for ROADMAP P11.95c case
(b): does ``CES(S1) == CES(S2)`` (as a label-independent structure) imply that
S1 and S2 are isomorphic (related by a single node permutation)?  (Even the
converse need not hold for a single *selected* CES when residual reading ties
split differently under relabeling.)  The ``->`` direction was the open
theoretical question that decided whether case (b) ("structural CES coincidence
without substrate isomorphism") is empty or a genuine distinct case.

**Finding (brute force on small binary substrates).**

* *In general the CES is NOT a complete invariant.*  Non-isomorphic substrates
  can share an identical CES -- identical down to repertoires and relations,
  under node relabeling.  Concrete n=2 reducible counterexamples are pinned
  below.

* *Even restricted to irreducible sole complexes (Phi_s > 0), the CES is NOT a
  complete invariant.*  At n=2 deterministic (2023), the 130 nonempty-CES
  irreducible cases (out of 134 positive-phi_s reachable cases, 4 having empty
  CES) have no cross-class collisions, which initially suggested completeness
  on complexes.  At n=3, explicit non-isomorphic sole complexes -- both a
  reversible pair under 2023 and a strictly positive stochastic pair under
  both 2023 and 2026 -- share an identical CES fingerprint and structure.

The label-independent fingerprint matches the roadmap's case-(b) definition:
each distinction is a vertex (mechanism, cause purview + specified-state *tie
set*, effect purview + tie set, cause phi, effect phi); each relation is an edge
(relata, purview, phi); the whole structure is minimised over all node
permutations.  Tie *sets* (not the tie-resolved winner) remove the choice among
specified states on each selected purview (without removing purview-selection
differences).
"""

from __future__ import annotations

import itertools

import numpy as np
import pytest

from pyphi import Substrate
from pyphi import System
from pyphi import automorphism
from pyphi.conf import config
from pyphi.conf import presets
from pyphi.convert import le_index2state
from pyphi.convert import state2le_index

_ROUND = 9  # deterministic phi is bit-exact across identical repertoires


# --------------------------------------------------------------------------- #
# Node-permutation relabeling (perm[i] = new label of old node i)
# --------------------------------------------------------------------------- #
def _relabel_state(state, perm):
    new = [0] * len(state)
    for i, val in enumerate(state):
        new[perm[i]] = val
    return tuple(new)


def _relabel_tpm(tpm, perm):
    n = len(perm)
    new = np.empty_like(tpm)
    for r in range(tpm.shape[0]):
        r_new = state2le_index(_relabel_state(le_index2state(r, n), perm))
        for i in range(n):
            new[r_new, perm[i]] = tpm[r, i]
    return new


def _substrate_state_iso(tpm1, s1, tpm2, s2):
    """True iff a single node permutation maps (tpm1, s1) exactly onto (tpm2, s2)."""
    return any(
        np.array_equal(_relabel_tpm(tpm1, perm), tpm2) and _relabel_state(s1, perm) == s2
        for perm in itertools.permutations(range(len(s1)))
    )


# --------------------------------------------------------------------------- #
# Label-independent CES fingerprint
# --------------------------------------------------------------------------- #
def _tie_states(specified_state):
    return {t.state for t in specified_state.ties} or {specified_state.state}


def _fingerprint_and_phi(tpm, state):
    """Compute the CES once and return its canonical fingerprint and system φ."""
    system = System(
        Substrate(
            np.asarray(tpm, dtype=float), cm=np.ones((len(state),) * 2, dtype=int)
        ),
        state,
    )
    ces = system.ces()
    dists = [
        {
            "mech": tuple(d.mechanism),
            "mstate": tuple(d.mechanism_state),
            "c_pv": tuple(d.cause.purview),
            "c_ties": frozenset(_tie_states(d.cause.specified_state)),
            "c_phi": round(float(d.cause.phi), _ROUND),
            "e_pv": tuple(d.effect.purview),
            "e_ties": frozenset(_tie_states(d.effect.specified_state)),
            "e_phi": round(float(d.effect.phi), _ROUND),
        }
        for d in ces.distinctions
    ]
    rels = [
        {
            "relata": tuple(
                tuple(int(getattr(x, "index", x)) for x in m) for m in r.mechanisms
            ),
            "pv": tuple(int(getattr(u, "index", u)) for u in r.purview),
            "phi": round(float(r.phi), _ROUND),
        }
        for r in ces.relations
    ]
    return _ces_fingerprint(dists, rels, len(state)), float(ces.sia.phi)


def _states_relabeled(states, nodes, perm):
    return tuple(
        sorted(
            tuple(sorted((perm[node], v) for node, v in zip(nodes, s, strict=True)))
            for s in states
        )
    )


def _ces_fingerprint(dists, rels, n):
    """Canonical fingerprint under all relabelings of the same CES."""
    best = None
    for perm in itertools.permutations(range(n)):
        d_recs = sorted(
            (
                tuple(sorted(perm[i] for i in d["mech"])),
                tuple(
                    sorted(
                        (perm[i], v) for i, v in zip(d["mech"], d["mstate"], strict=True)
                    )
                ),
                tuple(sorted(perm[i] for i in d["c_pv"])),
                d["c_phi"],
                _states_relabeled(d["c_ties"], d["c_pv"], perm),
                tuple(sorted(perm[i] for i in d["e_pv"])),
                d["e_phi"],
                _states_relabeled(d["e_ties"], d["e_pv"], perm),
            )
            for d in dists
        )
        r_recs = sorted(
            (
                tuple(sorted(tuple(sorted(perm[i] for i in m)) for m in r["relata"])),
                tuple(sorted(perm[i] for i in r["pv"])),
                r["phi"],
            )
            for r in rels
        )
        cand = (tuple(d_recs), tuple(r_recs))
        if best is None or cand < best:
            best = cand
    return best


# --------------------------------------------------------------------------- #
# Pinned counterexamples (found by the exhaustive n=2 search; see module docs)
# --------------------------------------------------------------------------- #
# Each is a pair of NON-isomorphic substrates (with a state) whose CESes are
# identical up to relabeling, proving the CES is not a complete substrate
# invariant.  Both members are reducible (Phi_s = 0).
_COUNTEREXAMPLES = {
    # NOTE: an "inert_unit" counterexample (node 0 frozen at 0 in A, at 1 in
    # B, CESes identical) existed under the earlier purview tie resolution.
    # The S1 cascade's largest-congruent-purview rule absorbs the frozen
    # unit into a tied purview, whose specified state then distinguishes the
    # two substrates — re-running the exhaustive n=2 search finds no
    # different-constant pair with a nonempty CES, so that incompleteness
    # channel is closed at n=2 and the pair below is the remaining witness.
    # A fully causally-active, full-support counterexample: every unit is both
    # written and read, and the CES touches every node (node 0 appears in the
    # effect purview), yet only node 1 specifies a distinction, leaving node 0's
    # transition rows free to differ between the two non-isomorphic substrates.
    "active_full_support": (
        ([[0, 0], [0, 0], [0, 1], [1, 0]], (0, 0)),
        ([[0, 0], [0, 0], [1, 1], [0, 0]], (0, 0)),
    ),
}


@pytest.fixture(autouse=True)
def _iit4_2023():
    """Pin the 2023 formalism with concrete relations: the CES fingerprint
    enumerates individual relations by their relata, which the analytical
    backend does not support."""
    with config.override(
        **presets.iit4_2023,
        relation_computation="CONCRETE",
        validate_system_states=False,
        progress_bars=False,
    ):
        yield


@pytest.mark.parametrize("name", list(_COUNTEREXAMPLES))
def test_ces_not_complete_invariant(name):
    """Non-isomorphic substrates can share an identical CES (case (b) is non-empty)."""
    (tpm_a, state_a), (tpm_b, state_b) = _COUNTEREXAMPLES[name]
    tpm_a, tpm_b = np.array(tpm_a, dtype=float), np.array(tpm_b, dtype=float)

    assert not _substrate_state_iso(tpm_a, state_a, tpm_b, state_b), (
        f"{name}: substrates must be non-isomorphic for a valid counterexample"
    )
    fp_a, phi_a = _fingerprint_and_phi(tpm_a, state_a)
    fp_b, phi_b = _fingerprint_and_phi(tpm_b, state_b)
    assert fp_a == fp_b, f"{name}: CESes differ, not a counterexample"
    # Both n=2 witnesses are reducible (see n=3 sole-complex witnesses below).
    assert phi_a <= 1e-9
    assert phi_b <= 1e-9


def test_fingerprint_isomorphism_sanity():
    """Sanity: an isomorphic (node-swapped) pair shares a fingerprint and is iso."""
    tpm = np.array([[0, 0], [0, 0], [0, 1], [1, 0]], dtype=float)
    perm = (1, 0)  # swap the two nodes
    tpm_swapped = _relabel_tpm(tpm, perm)
    state, state_swapped = (1, 0), _relabel_state((1, 0), perm)
    assert _substrate_state_iso(tpm, state, tpm_swapped, state_swapped)
    assert _fingerprint_and_phi(tpm, state) == _fingerprint_and_phi(
        tpm_swapped, state_swapped
    )


def test_exhaustive_n2_irreducible_systems_appear_complete():
    """Compare all nonempty structures and their irreducible subset in one pass."""
    irreducible = {}
    all_systems = {}
    for flat in itertools.product((0.0, 1.0), repeat=8):
        tpm = np.array(flat, dtype=float).reshape(4, 2)
        # For a deterministic TPM the distinct rows are exactly the reachable
        # states. This visits 4 * (4**4 - 3**4) = 700 substrate-state pairs.
        for state in sorted(set(map(tuple, tpm.astype(int)))):
            fp, phi = _fingerprint_and_phi(tpm, state)
            if not fp[0]:  # No distinctions.
                continue
            iso_key = min(
                (np.round(_relabel_tpm(tpm, p), 12).tobytes(), _relabel_state(state, p))
                for p in itertools.permutations(range(2))
            )
            all_systems.setdefault(fp, set()).add(iso_key)
            if phi > 1e-9:
                irreducible.setdefault(fp, set()).add(iso_key)
    assert irreducible
    irreducible_cex = [fp for fp, iso in irreducible.items() if len(iso) > 1]
    assert irreducible_cex == [], (
        f"unexpected counterexample among irreducible n=2 systems: {irreducible_cex}"
    )

    all_cex = [fp for fp, iso in all_systems.items() if len(iso) > 1]
    assert all_cex, "expected CES counterexamples among reducible n=2 systems"


def _reversible_3bit_tpm(images: tuple[int, ...]) -> np.ndarray:
    return np.array([[(img >> i) & 1 for i in range(3)] for img in images], dtype=float)


def _stochastic_3bit_tpm(delta: float) -> np.ndarray:
    rows = []
    for r in range(8):
        a, b, c = le_index2state(r, 3)
        p_a = 1 / 8 + 3 * c / 4 + delta * a * (2 * b - 1) * (2 * c - 1)
        p_b = 1 / 8 + 3 * a / 4
        p_c = 1 / 8 + 3 * b / 4
        rows.append([p_a, p_b, p_c])
    return np.array(rows, dtype=float)


def test_ces_not_complete_on_n3_reversible_complexes_2023():
    """Two non-isomorphic 3-bit reversible sole complexes share an identical CES."""
    tpm_x = _reversible_3bit_tpm((0, 2, 6, 3, 7, 5, 1, 4))
    tpm_y = _reversible_3bit_tpm((0, 2, 6, 3, 7, 4, 1, 5))
    state = (0, 0, 0)
    sub_x, sub_y = Substrate(tpm_x), Substrate(tpm_y)

    assert not _substrate_state_iso(tpm_x, state, tpm_y, state)
    assert not automorphism.are_substrates_isomorphic(sub_x, sub_y)

    for sub in (sub_x, sub_y):
        cs = sub.complexes(state)
        assert len(cs) == 1
        assert cs[0].unit_indices == (0, 1, 2)
        assert cs[0].phi > 0

    fp_x, phi_x = _fingerprint_and_phi(tpm_x, state)
    fp_y, phi_y = _fingerprint_and_phi(tpm_y, state)
    assert phi_x > 0 and phi_y > 0
    assert fp_x == fp_y
    assert automorphism.are_structures_isomorphic(sub_x.ces(state), sub_y.ces(state))


@pytest.mark.parametrize("preset", [presets.iit4_2023, presets.iit4_2026])
def test_ces_not_complete_on_n3_stochastic_complexes(preset):
    """Two non-isomorphic strictly positive 3-bit sole complexes share an identical CES."""
    tpm_a = _stochastic_3bit_tpm(1 / 32)
    tpm_b = _stochastic_3bit_tpm(1 / 16)
    state = (0, 0, 0)
    sub_a, sub_b = Substrate(tpm_a), Substrate(tpm_b)

    assert not _substrate_state_iso(tpm_a, state, tpm_b, state)
    assert not automorphism.are_substrates_isomorphic(sub_a, sub_b)

    with config.override(
        **preset,
        relation_computation="CONCRETE",
        validate_system_states=False,
        progress_bars=False,
    ):
        for sub in (sub_a, sub_b):
            cs = sub.complexes(state)
            assert len(cs) == 1
            assert cs[0].unit_indices == (0, 1, 2)
            assert cs[0].phi > 0

        fp_a, phi_a = _fingerprint_and_phi(tpm_a, state)
        fp_b, phi_b = _fingerprint_and_phi(tpm_b, state)
        assert phi_a > 0 and phi_b > 0
        assert fp_a == fp_b
        assert automorphism.are_structures_isomorphic(sub_a.ces(state), sub_b.ces(state))
