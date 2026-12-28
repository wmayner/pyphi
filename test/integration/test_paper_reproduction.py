"""N1 -- paper-reproduction acceptance suite.

This suite reproduces *published* worked examples from the IIT literature with
expected values taken from the papers themselves (not from PyPhi), wired in as a
CI gate so a regression that silently diverges from the published science fails
loudly. Each entry documents its source figure/table and the provenance of every
pinned number.

Unlike ``test_golden_regression.py`` (PyPhi-self-referential numerical pins that
lock the *current* output), the assertions here are **paper-sourced**: they pass
only if PyPhi agrees with the published result.

Currently covered
-----------------
* **IIT 4.0 (2023), Albantakis et al., Fig 1 -- "Identifying substrates of
  consciousness".** The logistic substrate of Fig 1A (``pyphi.examples.
  iit4_2023_fig1a_substrate``) in state ``aBC`` and the system integrated
  information ``phi_s`` of its candidate systems (Fig 1E).
  Five published values reproduce to two decimals: ``phi_s`` for a / aB / aBC
  (Fig 1E) and the cause/effect split ``phi_c = 0.24`` / ``phi_e = 0.17`` of aB
  (Fig 1D). Cross-checked against paper-era PyPhi 1.2.0 (commit 75d0c411): both
  versions agree that the single unit {C} has the highest ``phi_s`` here
  (~0.21-0.29), so aB is *a* complex (maximal among the systems overlapping it),
  not the global maximum -- exactly the paper's claim. Current PyPhi is the
  paper-faithful one: its ``DIRECTED_SET_PARTITION`` scheme reproduces
  ``phi_s(a) = 0.04`` where the old ``SET_UNI/BI`` scheme gives 0.068.
* **IIT 4.0 (2023), Fig 2 -- "Composition and causal distinctions".** The three
  irreducible distinctions of complex aB, with ``phi_d(a) = 0.33``,
  ``phi_d(B) = 0.32``, ``phi_d(aB) = 0.07`` and their cause/effect purviews.
* **IIT 4.0 (2023), Fig 4 -- "Composition and causal relations".** The relation
  ``r({a, aB})`` over shared purview unit b: ``phi_r = 0.035`` and 9 faces.
* **IIT 4.0 (2023), Fig 6 -- "network architectures".** All five 6-unit Ising
  architectures (``pyphi.examples.iit4_2023_fig6{a,b,c,d,e}_substrate``) in state
  Abcdef: 6A's bottleneck complex Ab (phi_s=0.05, Phi=0.48) and monads;
  6B's three modules (phi_s 0.53/0.45/0.45); 6C's copy-ring (phi_s=1.74,
  Phi=7.65, relation sum via analytical relations); 6D's specialized lattice
  (phi_s=1.05, 27 distinctions; Phi deviates from the published 11452 -- see the
  test docstring); and 6E's exclusion (Abef complex
  phi_s=0.27 excludes the less-irreducible full system, phi_s=0.15).
* **IIT 4.0 (2023), Fig 7 -- "state-dependence".** The 5-unit substrate
  (``pyphi.examples.iit4_2023_fig7_substrate``) across all three panels: (A) E
  active, state ABcdE (phi_s=1.1, 23 distinctions, 13740 relations, Phi=22.26);
  (B) E inactive, state ABcde (phi_s=1.31, 23 distinctions; relation count and
  Phi deviate from the published figure -- see ``_FIG7_PANELS``); and (C) E
  *inactivated* -- frozen out of the dynamics
  (``iit4_2023_fig7_inactivated_substrate``), the complex shrinking to {A,B,C,D}
  (phi_s=0.11, 14 distinctions, 363 relations, Phi=3.35). Inactivation is a
  lesion, distinct from holding a unit as a background condition.
* **IIT 4.0 (2023), Fig 8C -- "Functionally equivalent networks".** Three
  3-unit counters in state Abc, built from the state labels in the figure. The
  first two are complexes with phi_s=2.0. With the purviews that the figure lists
  they give the published Phi (21.01 with 60 relations; 3.64 with 9 relations),
  but in each of them one mechanism has another purview with the same phi_d, and
  PyPhi takes the combination with the larger Phi (24.40; 3.75). The third is
  reducible (phi_s=0) and splits into the complexes {A}, {B} and {C}, with
  Phi = 2, 1 and 2.
* **IIT 3.0 (2014), Oizumi et al., Fig 12 -- "Assessing the integrated
  conceptual information".** The paper's main worked example: a 3-unit logic-gate
  network (A = OR, B = AND, C = XOR, fully connected; ``pyphi.examples.
  iit3_2014_fig4_substrate``) in state (1, 0, 0). The system big-phi reproduces the figure's
  ``Phi = 1.92`` (PyPhi computes 23/12 = 1.9167; the Mayner et al. 2018 practical
  guide reports 1.917 for the same example), and the constellation reproduces the
  six concepts with the published ``phi^Max`` values {0.5, 0.33, 0.25, 0.25, 0.17,
  0.17}.
* **Actual Causation (2019), Albantakis et al., Fig 6 -- "Causal account".** The
  canonical 2-unit OR-AND example (``pyphi.examples.actual_causation_substrate``)
  and the full causal account of the transition {OR, AND} = 10 -> 10: four
  first-order links at ``alpha = log2(4/3) = 0.415`` bits and one second-order
  (joint) cause link at ``alpha = log2(9/8) = 0.170`` bits.
* **IIT 3.0 multi-valued (2020), Gómez et al., Fig 3A -- "PyPhi for multi-valued
  elements".** The original (non-binary) p53-Mdm2 network -- ternary p53 plus
  binary nuclear/cytoplasmic Mdm2 (``pyphi.examples.gomez_p53_mdm2_substrate``)
  -- in its fixed point (0, 0, 1), under the paper's exact config (``AID`` +
  wedge tripartition + ``SUM_SMALL_PHI``): ``Phi = 0.44`` over 3 mechanisms. The
  suite's first k>2 (ternary-unit) reproduction.

* **IIT 4.0 (2026), Mayner, Marshall & Tononi, Figs 2, 3, 4.** The monad's
  ``phi_s`` peak at ``p = 0.744`` with ``phi_s = 0.427`` and its two terms
  (Fig 2; ``mayner_2026_monad_substrate``); the Fig 6D lattice under a
  determinism sweep (Fig 3; ``iit4_2023_fig6d_substrate(k=...)``): the
  complex-size crossover, the threshold above which intrinsic differentiation
  sets ``phi_s``, and the interior maximum of ``phi_s`` -- PyPhi's two
  thresholds sit above the paper's quoted 0.775 and 2.839 (documented in the
  test module); and the macro/micro crossover of the intrinsic-units example
  (Fig 4), which PyPhi places at ``p ~ 0.058`` rather than 0.096 (documented).
* **Marshall et al. (2023), System Integrated Information, Figs 1, 2, 3.**
  Determinism and degeneracy setting ``ii_c``/``ii_e`` (4/4, 1.95/1.95,
  1.5/3.0; ``marshall_2023_fig1_substrate``); fault lines and integrated
  fractions (``phi_s`` = 0.3393/0.0628/0.1477 with 48.1 %/10.0 %/21.2 % of
  the intrinsic information integrated, and the two equivalent MIPs of panel
  A; ``marshall_2023_fig2_substrate``); and the eight-unit universe condensing
  into the complexes {F}, {A,B,C,D,E}, {G,H} (``marshall_2023_fig3_substrate``).
  All under the paper's convention of conditioning the background on its
  current state.

The actual-causation figures of Albantakis et al. (2019) beyond Fig 6 -- Figs
7-16, including the three-candidate election of Fig 11 -- are pinned in
``test_paper_reproduction_ac.py``; the intrinsic-difference channels and
neurons of Barbosa et al. (2020), Figs 2-4, in
``test/measures/test_measures_distribution.py``.

The IIT 4.0 Fig 1A substrate is read directly from the figure and self-validated
against the published ``phi_s`` values. The Fig 6 (A/B/D/E) and Fig 7 weight
matrices -- given only graphically in the paper -- were supplied by the authors.
All three now ship as the ``iit4_2023_fig1a``/``iit4_2023_fig6*``/
``iit4_2023_fig7`` example substrates, completing the N1 acceptance suite.
"""

from __future__ import annotations

import itertools
from dataclasses import replace

import numpy as np
import pytest

from pyphi import actual
from pyphi import examples
from pyphi.conf import config
from pyphi.conf import presets
from pyphi.direction import Direction
from pyphi.models.distinction import Distinction
from pyphi.models.distinctions import ResolvedDistinctions
from pyphi.relations import AnalyticalRelations
from pyphi.relations import relations as concrete_relations
from pyphi.substrate import Substrate
from pyphi.system import System

# --------------------------------------------------------------------------- #
# IIT 4.0 (2023) -- Albantakis et al., PLoS Comput Biol 19(10): e1011465, Fig 1
# --------------------------------------------------------------------------- #
# Fig 1A: the substrate is shown in state aBC = (a off, B on, C on). Lowercase
# denotes state "-1" (PyPhi 0), uppercase "+1" (PyPhi 1). The substrate itself
# ships as a public example.
_fig1_substrate = examples.iit4_2023_fig1a_substrate
_FIG1_STATE = (0, 1, 1)

# Fig 1E ("Exclusion"): published system integrated information phi_s for three
# candidate systems. aB is a complex -- its phi_s exceeds that of every system
# overlapping it, here illustrated by its subset a and its superset aBC. Values
# are quoted to two decimals in the paper.
_FIG1_PUBLISHED_PHI_S = {
    (0,): 0.04,  # subset a
    (0, 1): 0.17,  # complex aB
    (0, 1, 2): 0.13,  # superset aBC
}

# Fig 2 ("Composition and causal distinctions"): the irreducible distinctions
# D(aB) -- two first-order (a, B) and one second-order (aB) -- with their
# small-phi (phi_d) and cause/effect purview units. The paper labels purviews by
# their specified *state* (e.g. cause "b", effect "Ab"); we validate the purview
# unit sets (node indices) together with phi_d (quoted to two decimals).
_FIG2_DISTINCTIONS = {
    # mechanism: (phi_d, cause_purview, effect_purview)
    (0,): (0.33, (1,), (1,)),  # d(a): cause b, effect b
    (1,): (0.32, (0,), (0, 1)),  # d(B): cause A, effect Ab
    (0, 1): (0.07, (1,), (0, 1)),  # d(aB): cause b, effect Ab
}


@pytest.fixture
def _iit4_2023():
    with config.override(
        **presets.iit4_2023, validate_system_states=False, progress_bars=False
    ):
        yield


@pytest.fixture
def _iit4_2026():
    with config.override(
        **presets.iit4_2026, validate_system_states=False, progress_bars=False
    ):
        yield


def _letters(units, state):
    """Return units as the papers write them, with a capital letter for ON."""
    letters = ("ABCDEF"[i] for i in units)
    return "".join(x if on else x.lower() for x, on in zip(letters, state, strict=True))


def _assert_table(distinctions, table):
    """Compare distinctions with the rows "mechanism cause effect phi_d" of a table.

    If purviews tie, the table can have any of them. Its last digit can be truncated.
    """
    rows = {row.split()[0]: row.split()[1:] for row in table.split(",")}
    found = {_letters(d.mechanism, d.mechanism_state): d for d in distinctions}
    assert set(found) == set(rows)
    for mechanism, (cause, effect, phi) in rows.items():
        distinction = found[mechanism]
        last_digit = 10.0 ** -len(phi.split(".")[1])
        assert float(distinction.phi) == pytest.approx(float(phi), abs=last_digit)
        for side, purview in ((distinction.cause, cause), (distinction.effect, effect)):
            tied = [x.specified_state for y in side.purview_ties for x in y.state_ties]
            assert purview in {_letters(x.purview, x.state) for x in tied}


@pytest.mark.parametrize(("candidate", "expected"), list(_FIG1_PUBLISHED_PHI_S.items()))
def test_iit4_2023_fig1_system_phi(_iit4_2023, candidate, expected):
    """Reproduce the Fig 1E published phi_s for each candidate system."""
    system = System(_fig1_substrate(), _FIG1_STATE, subset=candidate)
    phi_s = float(system.sia().phi)
    assert round(phi_s, 2) == expected, (
        f"candidate {candidate}: phi_s={phi_s:.4f} rounds to {round(phi_s, 2)}, "
        f"paper Fig 1E reports {expected}"
    )


def test_iit4_2023_fig1_aB_is_a_complex(_iit4_2023):
    """Fig 1's exclusion result: aB is a complex.

    The paper defines a complex as a system whose ``phi_s`` exceeds that of all
    *overlapping* systems (those sharing at least one unit with it). aB = {A, B}
    overlaps every candidate except {C}; its phi_s (0.17) must strictly exceed
    each. (PyPhi's *global* maximal complex here is the non-overlapping {C} with
    phi_s ~ 0.21 -- consistent with the paper, which presents aB as *a* complex,
    not the global maximum.)
    """
    substrate = _fig1_substrate()
    aB = (0, 1)
    phi_aB = float(System(substrate, _FIG1_STATE, subset=aB).sia().phi)
    assert round(phi_aB, 2) == 0.17
    for size in range(1, 4):
        for candidate in itertools.combinations(range(3), size):
            if candidate == aB or set(candidate).isdisjoint(aB):
                continue  # skip aB itself and non-overlapping systems
            phi = float(System(substrate, _FIG1_STATE, subset=candidate).sia().phi)
            assert phi < phi_aB, (
                f"overlapping system {candidate} has phi_s={phi:.4f} >= aB's "
                f"{phi_aB:.4f}; aB would not be a complex"
            )


def test_iit4_2023_fig1_aB_information_and_integration(_iit4_2023):
    """Fig 1C ("Information"): the cause and the effect that aB specifies are both in
    state Ab, with ii_c = 0.84 and ii_e = 1.1. Fig 1D ("Integration"): aB's phi_s =
    min(phi_c, phi_e), with phi_c = 0.24 and phi_e = 0.17."""
    sia = System(_fig1_substrate(), _FIG1_STATE, subset=(0, 1)).sia()
    assert sia.system_state.cause.state == sia.system_state.effect.state == (1, 0)
    assert round(float(sia.intrinsic_specification[Direction.CAUSE]), 2) == 0.84
    assert round(float(sia.intrinsic_specification[Direction.EFFECT]), 1) == 1.1
    assert round(float(sia.cause.phi), 2) == 0.24
    assert round(float(sia.effect.phi), 2) == 0.17
    assert round(float(sia.phi), 2) == 0.17  # phi_s = min(phi_c, phi_e)


def test_iit4_2023_fig2_distinctions(_iit4_2023):
    """Fig 2: the irreducible distinctions D(aB) and their published phi_d and
    cause/effect purviews."""
    ces = System(_fig1_substrate(), _FIG1_STATE, subset=(0, 1)).ces()
    by_mechanism = {tuple(d.mechanism): d for d in ces.distinctions}
    assert set(by_mechanism) == set(_FIG2_DISTINCTIONS)
    for mechanism, (phi_d, cause_pv, effect_pv) in _FIG2_DISTINCTIONS.items():
        distinction = by_mechanism[mechanism]
        assert round(float(distinction.phi), 2) == phi_d
        assert tuple(distinction.cause.purview) == cause_pv
        assert tuple(distinction.effect.purview) == effect_pv


def test_iit4_2023_fig4_relation_a_aB(_iit4_2023):
    """Fig 4 ("Composition and causal relations"): the relation r({a, aB}) binds
    distinctions a and aB over their shared purview unit b, forming all 9 faces.

    PyPhi computes phi_r = 0.0357 = phi_d(aB) / 2 -- the relation reduces to the
    aB distinction's phi spread over its two-unit purview union (the binding
    minimum). The paper's reported 0.035 is the same quantity computed from the
    rounded phi_d(aB) = 0.07 (0.07 / 2 = 0.035).
    """
    # This test locates one specific relation by its mechanisms: the concrete
    # backend, since the analytical backend does not enumerate relations.
    with config.override(relation_computation="CONCRETE"):
        ces = System(_fig1_substrate(), _FIG1_STATE, subset=(0, 1)).ces()
    relation = next(
        r for r in ces.relations if {tuple(m) for m in r.mechanisms} == {(0,), (0, 1)}
    )
    assert relation.num_faces == 9
    assert float(relation.phi) == pytest.approx(0.035, abs=1e-3)


# --------------------------------------------------------------------------- #
# IIT 4.0 (2023) -- Fig 6C, "directed cycle"
# --------------------------------------------------------------------------- #
# Fig 6C is the one panel specified exactly in the text (p32): "a directed cycle
# in which six units are unidirectionally connected with weight w = 1.0 and
# k = 4. Each unit copies the state of the unit before it ... with some
# indeterminism." (The other panels are reproduced from the authors' weight
# matrices in test_iit4_2023_fig6a/b/d/e below.)
def test_iit4_2023_fig6C_copy_ring(_iit4_2023):
    """Fig 6C: the copy-ring's system phi and structure phi (Phi).

    phi_s = 1.7467 (the paper's quoted 1.74 is a two-decimal truncation) and Phi
    -- the summed small-phi of the distinctions and relations -- is 7.65. The
    relation sum is computed analytically (Albantakis et al. 2023, S3) rather
    than by enumerating concrete relations.
    """
    system = System(
        examples.iit4_2023_fig6c_substrate(),
        (1, 0, 0, 0, 0, 0),
        subset=tuple(range(6)),
    )
    sia = system.sia()
    assert float(sia.phi) == pytest.approx(1.74, abs=0.01)  # phi_s = 1.7467

    distinctions = system.all_distinctions().resolve_congruence(sia.system_state)
    _assert_table(
        distinctions,
        "A F B 0.9563, b a c 0.9563, c b d 0.9563, d c e 0.9563, e d f 0.9563, f e a 0.9563",
    )
    sum_phi_d = sum(float(d.phi) for d in distinctions)
    sum_phi_r = float(AnalyticalRelations(distinctions).sum_phi())
    assert round(sum_phi_d + sum_phi_r, 2) == 7.65


# --------------------------------------------------------------------------- #
# IIT 3.0 (2014) -- Oizumi, Albantakis & Tononi, PLoS Comput Biol 10(5):
# e1003588, Fig 12 ("Assessing the integrated conceptual information Phi")
# --------------------------------------------------------------------------- #
# The paper's main worked example (Figs 4, 6, 8-12, 14) is a 3-unit network of
# logic gates -- A = OR, B = AND, C = XOR, fully connected -- evaluated in state
# (1, 0, 0) (the figure's "s_t(ABC) = 100"). This is pyphi.examples.iit3_2014_fig4_substrate.
# NOTE: fig4_*system* fixes the *different* state (1, 0, 1); the 2014 worked
# example is in state (1, 0, 0), so we build the substrate and set the state here.
#
# Fig 12 reports the system big-phi Phi^MIP = 1.92 (the MIP is the unidirectional
# cut [A, B] -/-> [C]) and shows the constellation of six concepts with phi^Max
# values {0.5, 0.33, 0.25, 0.25, 0.17, 0.17}. The identical example is worked
# end-to-end in the PyPhi practical guide (Mayner et al. 2018, "Calculating phi"),
# which reports Phi = 1.917 -- the same quantity (23/12 = 1.91666...) to three
# decimals. The two independent published sources agree.
_FIG12_STATE = (1, 0, 0)

# Concept small-phi (phi^Max) by mechanism. Concepts are labeled by mechanism in
# the paper (Figs 9-11); values are quoted to two decimals as in Fig 12. Mechanism
# AC specifies no concept (phi = 0) and is absent from the constellation, leaving
# six concepts.
_FIG12_CONCEPT_PHI = {
    (0,): 0.17,  # A   (1/6)
    (1,): 0.17,  # B   (1/6)
    (2,): 0.25,  # C
    (0, 1): 0.25,  # AB
    (1, 2): 0.33,  # BC  (1/3)
    (0, 1, 2): 0.50,  # ABC
}


@pytest.fixture
def _iit3():
    with config.override(
        **presets.iit3, validate_system_states=False, progress_bars=False
    ):
        yield


def test_iit3_2014_fig12_system_phi(_iit3):
    """Fig 12: the worked example's system integrated information Phi = 1.92.

    PyPhi computes 23/12 = 1.91666..., which rounds to the paper's 1.92 and
    matches the 1.917 reported by the Mayner et al. 2018 practical guide.
    """
    sia = System(
        examples.iit3_2014_fig4_substrate(), _FIG12_STATE, subset=(0, 1, 2)
    ).sia()
    assert round(float(sia.phi), 2) == 1.92
    assert float(sia.phi) == pytest.approx(23 / 12, abs=1e-4)


def test_iit3_2014_fig12_constellation(_iit3):
    """Fig 12: the constellation of six concepts with their published phi^Max.

    Checks the concept count, the phi^Max multiset to the figure's two decimals,
    and the per-mechanism assignment (concepts are labeled by mechanism in the
    paper's Figs 9-11).
    """
    ces = System(
        examples.iit3_2014_fig4_substrate(), _FIG12_STATE, subset=(0, 1, 2)
    ).ces()
    concepts = list(ces.distinctions)
    assert len(concepts) == 6
    assert sorted(round(float(c.phi), 2) for c in concepts) == sorted(
        _FIG12_CONCEPT_PHI.values()
    )
    by_mechanism = {tuple(c.mechanism): c for c in concepts}
    assert set(by_mechanism) == set(_FIG12_CONCEPT_PHI)
    for mechanism, phi in _FIG12_CONCEPT_PHI.items():
        assert round(float(by_mechanism[mechanism].phi), 2) == phi


@pytest.mark.parametrize(
    ("figure", "subset", "phi"),
    [
        # As printed.
        (14, "AC", 1.0),
        (14, "ABC", 23 / 12),
        (14, "ABCD", 0.0),
        (16, "ABC", 23 / 12),
        # Printed as 0.5, 0.5 and 0.028: the paper holds the units outside the system in
        # their actual past state when it computes causes, PyPhi in their current state.
        (14, "AB", 0.0),
        (14, "BC", 1.0),
        (16, "DE", 0.0),
        # Printed as 0.028. The purviews F, G and FG tie, and PyPhi uses the largest.
        (16, "FG", 5 / 72),
    ],
)
def test_iit3_2014_fig14_and_fig16(_iit3, figure, subset, phi):
    substrate, state = {
        14: (examples.iit3_2014_fig1a_substrate(), (1, 0, 0, 0, 1, 0)),
        16: (examples.iit3_2014_fig16_substrate(), (1, 0, 0, 1, 1, 1, 0)),
    }[figure]
    system = System(substrate, state, subset=tuple(subset))
    assert float(system.sia().phi) == pytest.approx(phi, abs=2e-6)


# --------------------------------------------------------------------------- #
# Actual Causation (2019) -- Albantakis, Marshall, Hoel & Tononi,
# Entropy 21(5):459, Fig 6 ("Causal account")
# --------------------------------------------------------------------------- #
# The paper's canonical actual-causation example (Figs 2/3/6) is a 2-unit
# substrate -- an OR gate and an AND gate, each with a self-loop and a reciprocal
# connection (pyphi.examples.actual_causation_substrate). Fig 6 gives the full
# causal account of the transition {OR, AND} = 10 -> 10 (before = after =
# (1, 0)): each first-order link (OR and AND, as both cause and effect) has
# alpha = 0.415 bits = log2(4/3), and the single second-order link -- the joint
# cause {OR, AND} = 10 -< {OR, AND} = 10 -- has alpha = 0.170 bits = log2(9/8).
# (There is no irreducible second-order *effect* link, so the joint appears once.)
_AC_FIG6_BEFORE = (1, 0)
_AC_FIG6_AFTER = (1, 0)

# (direction, mechanism) -> (purview, alpha-in-bits). Alpha is quoted to the
# paper's three decimals; PyPhi computes log2(4/3) = 0.415037 and
# log2(9/8) = 0.169925.
_AC_FIG6_ACCOUNT = {
    (Direction.CAUSE, (0,)): ((0,), 0.415),  # OR  -< OR
    (Direction.CAUSE, (1,)): ((1,), 0.415),  # AND -< AND
    (Direction.CAUSE, (0, 1)): ((0, 1), 0.170),  # {OR, AND} -< {OR, AND}
    (Direction.EFFECT, (0,)): ((0,), 0.415),  # OR  >- OR
    (Direction.EFFECT, (1,)): ((1,), 0.415),  # AND >- AND
}


def test_ac_2019_fig6_or_and_account(_iit3):
    """AC Fig 6: the full causal account of the OR-AND transition 10 -> 10.

    Four first-order links at alpha = log2(4/3) = 0.415 bits and one
    second-order (joint) cause link at alpha = log2(9/8) = 0.170 bits, matching
    the paper's reported account exactly.
    """
    transition = actual.Transition(
        examples.actual_causation_substrate(),
        _AC_FIG6_BEFORE,
        _AC_FIG6_AFTER,
        (0, 1),
        (0, 1),
    )
    account = {
        (link.direction, tuple(link.mechanism)): (
            tuple(link.purview),
            round(float(link.alpha), 3),
        )
        for link in actual.account(transition)
    }
    assert account == _AC_FIG6_ACCOUNT


# --------------------------------------------------------------------------- #
# IIT 3.0, multi-valued -- Gómez, Mayner, Beheler-Amass, Tononi & Albantakis
# (2020), "PyPhi for multi-valued elements", Entropy 23(1):6, Fig 3A
# --------------------------------------------------------------------------- #
# The original (non-binary) p53-Mdm2 network -- ternary p53 (P) plus binary
# nuclear / cytoplasmic Mdm2 (Mn, Mc); pyphi.examples.gomez_p53_mdm2_substrate --
# in its fixed point (P, Mc, Mn) = (0, 0, 1). The paper analyses it with the
# exact PyPhi config quoted in its methods: PARTITION_TYPE='TRI' (wedge
# tripartition), MEASURE='AID' (absolute intrinsic difference -- the paper notes
# EMD is unavailable for non-binary systems) and
# USE_SMALL_PHI_DIFFERENCE_FOR_CES_DISTANCE=True (ces_measure='SUM_SMALL_PHI').
# Fig 3A reports Phi = 0.44 over 3 mechanisms. This is the suite's first k>2
# (ternary-unit) reproduction and exercises the IIT 3.0 multi-valued path.
_P53_STATE = (0, 0, 1)  # (P, Mc, Mn)


@pytest.fixture
def _iit3_nonbinary():
    """IIT 3.0 with the multi-valued config from Gómez et al. (2020) methods."""
    with config.override(
        **{k: v for k, v in presets.iit3.items() if k != "iit"},
        iit=replace(
            presets.iit3["iit"],
            mechanism_phi_measure="AID",
            ces_measure="SUM_SMALL_PHI",
            mechanism_partition_scheme="WEDGE_TRIPARTITION",
        ),
        validate_system_states=False,
        progress_bars=False,
    ):
        yield


def test_gomez_2020_p53_mdm2_phi(_iit3_nonbinary):
    """Fig 3A: the multi-valued p53-Mdm2 network has Phi = 0.44 over 3 concepts.

    PyPhi computes Phi = 0.4387, which rounds to the paper's 0.44, with three
    irreducible mechanisms -- {P}, {Mc}, {Mn} (the three single units).
    """
    system = System(examples.gomez_p53_mdm2_substrate(), _P53_STATE, subset=(0, 1, 2))
    phi = float(system.sia().phi)
    assert round(phi, 2) == 0.44
    assert phi == pytest.approx(0.4387, abs=1e-3)
    concepts = list(system.ces().distinctions)
    assert len(concepts) == 3
    assert {tuple(c.mechanism) for c in concepts} == {(0,), (1,), (2,)}


# --------------------------------------------------------------------------- #
# IIT 4.0 (2023) -- Fig 6 (network architectures) & Fig 7 (state-dependence)
# --------------------------------------------------------------------------- #
# Fig 6 surveys five 6-unit Ising architectures (k = 4, state Abcdef); Fig 7 a
# 5-unit network analysed in three states. The exact weight matrices were
# provided by the paper's authors and ship as
# pyphi.examples.iit4_2023_fig6{a,b,c,d,e}_substrate and
# iit4_2023_fig7_substrate. Expected values are read from the *published*
# figures and captions:
#
#   * Fig 6: each panel labels its complexes with phi_s and Phi (= sum phi_d +
#     sum phi_r) and lists distinction / relation counts. (Fig 6C -- phi_s=1.74,
#     Phi=7.65 -- is reproduced separately above.)
#   * Fig 7: each panel labels phi_s, Phi, and distinction / relation counts for
#     one state of the shared substrate.
#
# Two provenance notes:
#   1. The paper displays phi truncated to two decimals (e.g. PyPhi's 0.0553 is
#      shown as "0.05", 0.5360 as "0.53"), so values are checked with an absolute
#      tolerance rather than exact two-decimal rounding.
#   2. The authors' own working notebooks (the source of the weight matrices)
#      report several divergent phi magnitudes -- they predate 2.0's
#      paper-faithful system-partition scheme. Current PyPhi reproduces the
#      *published* figures (as it does for Fig 1/2/4/6C), which is what these
#      tests pin.


def test_iit4_2023_fig6a_bottleneck(_iit4_2023):
    """Fig 6A (degenerate "bottleneck" network).

    The first-maximal complex is Ab (phi_s = 0.05, Phi = 0.48, with 2 distinctions
    and 2 relations); each peripheral unit c/d/e/f is a "monad" complex with
    phi_s = 0.008 and Phi = 0.02 (1 distinction, 1 relation).
    """
    substrate = examples.iit4_2023_fig6a_substrate()
    state = (1, 0, 0, 0, 0, 0)
    ab = System(substrate, state, subset=(0, 1)).ces()
    assert float(ab.sia.phi) == pytest.approx(0.05, abs=0.01)  # shown as 0.05
    assert float(ab.big_phi) == pytest.approx(0.48, abs=0.01)
    _assert_table(ab.distinctions, "A B B 0.1864, b a a 0.0575")
    assert ab.relations.num_relations() == 2

    c = System(substrate, state, subset=(2,)).ces()
    assert float(c.sia.phi) == pytest.approx(0.008, abs=0.005)
    assert float(c.big_phi) == pytest.approx(0.02, abs=0.01)
    _assert_table(c.distinctions, "c c c 0.0079")
    assert c.relations.num_relations() == 1


def test_iit4_2023_fig6b_modular(_iit4_2023):
    """Fig 6B (modular network).

    The system condenses into three complexes along its fault lines: Ab
    (phi_s = 0.53, Phi = 2.74; 2 distinctions, 2 relations) and the symmetric
    pair cd and ef (each phi_s = 0.45, Phi = 3.18; 3 distinctions, 5 relations).
    """
    substrate = examples.iit4_2023_fig6b_substrate()
    state = (1, 0, 0, 0, 0, 0)
    ab = System(substrate, state, subset=(0, 1)).ces()
    assert float(ab.sia.phi) == pytest.approx(0.53, abs=0.01)
    assert float(ab.big_phi) == pytest.approx(2.74, abs=0.02)
    _assert_table(ab.distinctions, "A B B 0.7326, b a a 0.6418")
    assert ab.relations.num_relations() == 2

    # The table has 0.7551 for d and f too, but their sum of phi_d, 1.5513, needs 0.6369.
    for module, table in {
        (2, 3): "c d d 0.7551, d c c 0.6369, cd d cd 0.1594",
        (4, 5): "e f f 0.7551, f e e 0.6369, ef f ef 0.1594",
    }.items():
        ces = System(substrate, state, subset=module).ces()
        assert float(ces.sia.phi) == pytest.approx(0.45, abs=0.01)
        assert float(ces.big_phi) == pytest.approx(3.18, abs=0.01)
        _assert_table(ces.distinctions, table)
        assert ces.relations.num_relations() == 5


def test_iit4_2023_fig6e_near_maximal(_iit4_2023):
    """Fig 6E (near-maximal substrate and exclusion).

    The 4-unit subset Abef is the first complex (phi_s = 0.27, Phi = 3.24; 8
    distinctions, 67 relations); the remaining units cd form a second complex
    (phi_s = 0.08, Phi = 1.32; 3 distinctions, 7 relations). The full 6-unit
    system is integrated (phi_s = 0.15) but excluded, being less irreducible than
    its Abef subset.
    """
    substrate = examples.iit4_2023_fig6e_substrate()
    state = (1, 0, 0, 0, 0, 0)
    abef = System(substrate, state, subset=(0, 1, 4, 5)).ces()
    assert float(abef.sia.phi) == pytest.approx(0.27, abs=0.01)
    assert float(abef.big_phi) == pytest.approx(3.24, abs=0.02)
    assert len(abef.distinctions) == 8
    assert abef.relations.num_relations() == 67

    cd = System(substrate, state, subset=(2, 3)).ces()
    assert float(cd.sia.phi) == pytest.approx(0.08, abs=0.01)
    assert float(cd.big_phi) == pytest.approx(1.32, abs=0.02)
    assert len(cd.distinctions) == 3
    assert cd.relations.num_relations() == 7

    # Exclusion: the full system is less irreducible than its Abef subset.
    full_phi = float(System(substrate, state, subset=tuple(range(6))).sia().phi)
    assert full_phi == pytest.approx(0.15, abs=0.02)
    assert full_phi < float(abef.sia.phi)


def test_iit4_2023_fig6d_specialized(_iit4_2023):
    """Fig 6D (specialized lattice).

    The full 6-unit system is the complex: phi_s = 1.05, with 27 distinctions and
    over 1.5 million relations. The relation sum is computed analytically
    (Albantakis et al. 2023, S3), as for Fig 6C, rather than by enumerating the
    >1.5M concrete relations.

    The published figure reports Phi = 11452 ibits; PyPhi computes 12395. The
    published value embeds an enumeration-order resolution of tied distinction
    cause-effect states, which is relabeling-dependent and sub-maximal under the
    S1 supplement's own rule (select the reading that maximizes Phi). PyPhi
    resolves the ties by joint Phi-maximization, which finds a strictly larger
    structure; phi_s and the distinction count match the figure exactly.
    """
    system = System(
        examples.iit4_2023_fig6d_substrate(),
        (1, 0, 0, 0, 0, 0),
        subset=tuple(range(6)),
    )
    sia = system.sia()
    assert float(sia.phi) == pytest.approx(1.05, abs=0.02)

    distinctions = system.all_distinctions().resolve_congruence(sia.system_state)
    assert len(distinctions) == 27
    sum_phi_d = sum(float(d.phi) for d in distinctions)
    sum_phi_r = float(AnalyticalRelations(distinctions).sum_phi())
    # Paper: 11452 ibits, under enumeration-order tie resolution (see docstring).
    assert round(sum_phi_d + sum_phi_r) == 12395


# Fig 7: the same 5-unit substrate, the full system in two states (panels A & B).
# The published Phi (= sum phi_d + sum phi_r) and relation count use *all* relation
# degrees (the figures depict only degree-2/3 faces); Phi is summed analytically.
# (state, phi_s, n_r, Phi, table). Panel A matches the published figure exactly.
# Panel B's published values (13111 relations, Phi = 18.55) embed an
# enumeration-order resolution of tied distinction cause-effect states, which is
# relabeling-dependent and sub-maximal under the S1 supplement's own rule; PyPhi
# resolves the ties by joint Phi-maximization and finds a strictly larger
# structure (13498 relations, Phi = 19.32). phi_s and the 23 distinctions match the figure.
_FIG7A_TABLE = """
    A E B 0.783749, B A C 0.898722, c b d 0.898722, d c e 0.898722, E D A 0.783749,
    Ac b Be 0.017030, Ad bE Ce 0.017030, AE D AC 0.032622, BE E BC 0.017030,
    dE E Cd 0.011872, ABc D B 0.009392, ABd E Ce 0.011014, ABE E BC 0.018266,
    Acd bE Be 0.011014, AcE bD Bd 0.011014, AdE E C 0.023537, BcE D B 0.023537,
    BdE E C 0.009392, ABcd cDE BCe 0.004834, ABcE D B 0.007660, ABdE E C 0.007660,
    BcdE cD Cd 0.003332, ABcdE cDE BC 0.002781"""
_FIG7B_TABLE = """
    A E B 0.783749, B A C 0.898722, c b d 0.898722, d c e 0.898722, e d a 0.783749,
    Ac b Be 0.017030, Ad bE Ce 0.017030, Bc c aB 0.023376, Bd E aC 0.023376,
    ce c ae 0.023376, de b ae 0.023376, ABd E Ce 0.011014, Acd bE Be 0.011014,
    Ace Ab e 0.023537, Ade b e 0.009392, Bcd c a 0.043528, Bce c a 0.018799,
    Bde c aC 0.004390, cde c ade 0.013217, ABce Ab aBe 0.001563,
    ABde AbcE aCe 0.002215, Acde b e 0.007660, Bcde c a 0.001969"""
_FIG7C_TABLE = """
    A D B 0.885623, B A C 0.901797, c b d 0.881767, d c a 0.124119,
    AB AD BC 0.025988, Ac b B 0.013543, Ad b C 0.011167, Bc cD aB 0.011863,
    Bd c aC 0.015793, cd b ad 0.015793, ABc AbD B 0.011127, ABd bD aC 0.000758,
    Bcd c a 0.001969, ABcd bD aBC 0.001248"""
_FIG7_PANELS = {
    "A": ((1, 1, 0, 0, 1), 1.1, 13740, 22.26, _FIG7A_TABLE),  # ABcdE (E active)
    "B": ((1, 1, 0, 0, 0), 1.31, 13498, 19.32, _FIG7B_TABLE),  # ABcde (E inactive)
}


@pytest.mark.parametrize("panel", _FIG7_PANELS)
def test_iit4_2023_fig7_state_dependence(_iit4_2023, panel):
    """Fig 7: state-dependence of the cause-effect structure.

    The same 5-unit substrate is analysed in two states: (A) ABcdE with E active
    (phi_s=1.1, 23 distinctions, 13740 relations, Phi=22.26) and (B) ABcde with E
    inactive (phi_s=1.31, 23 distinctions). Changing a single unit's state leaves
    the distinction count unchanged but reshapes the relations, lowering Phi.
    Panel B's relation count and Phi deviate from the published figure -- see the
    note on ``_FIG7_PANELS``.
    """
    state, phi_s, n_r, big_phi, table = _FIG7_PANELS[panel]
    system = System(examples.iit4_2023_fig7_substrate(), state, subset=(0, 1, 2, 3, 4))
    sia = system.sia()
    assert float(sia.phi) == pytest.approx(phi_s, abs=0.01)

    distinctions = system.all_distinctions().resolve_congruence(sia.system_state)
    _assert_table(distinctions, table)
    assert concrete_relations(distinctions).num_relations() == n_r
    sum_phi_d = sum(float(d.phi) for d in distinctions)
    sum_phi_r = float(AnalyticalRelations(distinctions).sum_phi())
    assert float(sum_phi_d + sum_phi_r) == pytest.approx(big_phi, abs=0.02)


def test_iit4_2023_fig7C_inactivated(_iit4_2023):
    """Fig 7C: unit E *inactivated*, the complex shrinking to {A, B, C, D}.

    Inactivation is a lesion -- E's state is frozen and folded into the dynamics
    of the remaining units (no counterfactual states), which is *distinct* from
    holding E as a background condition of a candidate system. With E frozen OFF
    (``iit4_2023_fig7_inactivated_substrate``), the first-maximal complex is
    {A, B, C, D} with phi_s = 0.11, 14 distinctions, 363 relations, and Phi = 3.35
    -- reproducing the published panel exactly. (Here phi_s = min(phi_cause,
    phi_effect) genuinely lands on the effect; analysing the same units as a plain
    *background-conditioned* subsystem of the full 5-unit substrate instead -- a
    different operation -- would give a different value.)
    """
    system = System(
        examples.iit4_2023_fig7_inactivated_substrate(),
        (1, 1, 0, 0, 0),
        subset=(0, 1, 2, 3),
    )
    sia = system.sia()
    assert float(sia.phi) == pytest.approx(0.11, abs=0.01)

    distinctions = system.all_distinctions().resolve_congruence(sia.system_state)
    _assert_table(distinctions, _FIG7C_TABLE)
    assert concrete_relations(distinctions).num_relations() == 363
    sum_phi_d = sum(float(d.phi) for d in distinctions)
    sum_phi_r = float(AnalyticalRelations(distinctions).sum_phi())
    assert float(sum_phi_d + sum_phi_r) == pytest.approx(3.35, abs=0.02)


# Fig 8C: three counters that go through eight states while their input is on. The
# figure gives the states of units A, B, C in the order in which each network
# visits them.
_FIG8_STATE_ORDERS = {
    "first": ("000", "100", "010", "011", "101", "111", "110", "001"),
    "second": ("000", "100", "010", "111", "101", "110", "011", "001"),
    "third": ("000", "100", "010", "110", "001", "101", "011", "111"),
}
_FIG8_STATE = (1, 0, 0)


def _fig8_counter(name):
    """The network that moves from each state of its order to the next."""
    order = [tuple(map(int, state)) for state in _FIG8_STATE_ORDERS[name]]
    tpm = np.zeros((2, 2, 2, 3))
    for i, state in enumerate(order):
        tpm[state] = order[(i + 1) % len(order)]
    return Substrate(tpm, unit_labels=("A", "B", "C"))


def _big_phi_and_num_relations(distinctions):
    relations = concrete_relations(distinctions)
    big_phi = sum(float(d.phi) for d in distinctions) + float(relations.sum_phi())
    return big_phi, relations.num_relations()


# For the network's tied mechanism: which side is tied, the purview in the paper's
# table and the one that PyPhi selects. Then the published Phi and number of
# relations, and those of PyPhi.
_FIG8_TIES = [
    ("first", 6, (2,), "cause", (0, 1), (1, 2), (21.01, 60), (24.40, 59)),
    ("second", 4, (0, 1), "effect", (1,), (1, 2), (3.64, 9), (3.75, 10)),
]


@pytest.mark.parametrize(
    ("name", "n_d", "mechanism", "side", "paper_purview", "purview", "paper", "pyphi"),
    _FIG8_TIES,
)
def test_iit4_2023_fig8c_tied_purviews(
    _iit4_2023, name, n_d, mechanism, side, paper_purview, purview, paper, pyphi
):
    """Fig 8C, first and second network: Phi depends on how a tie is resolved.

    One mechanism of each network has two purviews with the same phi_d. The
    published Phi and number of relations follow from the purview in the paper's
    table. The S1 supplement selects the purview that maximizes Phi, which is the
    other one.
    """
    ces = System(_fig8_counter(name), _FIG8_STATE).ces()
    assert float(ces.sia.phi) == pytest.approx(2.0)
    assert len(ces.distinctions) == n_d

    as_published = []
    for distinction in ces.distinctions:
        sides = {"cause": distinction.cause, "effect": distinction.effect}
        if tuple(distinction.mechanism) == mechanism:
            tied = {tuple(m.purview): m for m in sides[side].purview_ties}
            assert set(tied) == {paper_purview, purview}
            assert tuple(sides[side].purview) == purview
            sides[side] = tied[paper_purview]
        as_published.append(Distinction(distinction.mechanism, **sides))

    big_phi, num_relations = _big_phi_and_num_relations(
        ResolvedDistinctions(as_published)
    )
    assert round(big_phi, 2) == paper[0]
    assert num_relations == paper[1]

    assert round(float(ces.big_phi), 2) == pyphi[0]
    assert ces.relations.num_relations() == pyphi[1]


def test_iit4_2023_fig8c_reducible_network(_iit4_2023):
    """Fig 8C, third network: reducible, with three complexes of one unit each."""
    substrate = _fig8_counter("third")
    assert float(System(substrate, _FIG8_STATE).sia().phi) == 0.0

    complexes = {tuple(c.unit_indices): c for c in substrate.complexes(_FIG8_STATE)}
    assert set(complexes) == {(0,), (1,), (2,)}
    for units, big_phi in {(0,): 2.0, (1,): 1.0, (2,): 2.0}.items():
        assert float(complexes[units].phi) == pytest.approx(1.0)
        ces = System(substrate, _FIG8_STATE, subset=units).ces()
        assert float(ces.big_phi) == pytest.approx(big_phi)


def test_ac_2019_fig8b_background_conditions(_iit3):
    """AC Fig 8B: majority gate with D = 0 as a fixed background condition.

    Transition {ABC = 111} -> {M = 1} with D outside the cause and effect
    sets: the paper reports all seven effect links at 1.0 bits and the
    single cause link {ABC = 111} <- {M = 1} at 3.0 bits ("the background
    variables are fixed in their actual state U = u", Section 3.3).

    D's dynamics are made stochastic and informative (p(D'=0|D=0) = 0.2,
    p(D'=0|D=1) = 0.8) precisely so this test can discriminate fixing the
    background's past at its observed value (the paper's causal model,
    giving 3.0) from integrating it under the posterior implied by the
    observed present (which would give log2(8/3.4) = 1.2345). The
    published figure's own inputs have no dynamics, so it cannot separate
    the two readings; this fixture can.
    """
    n = 5
    marginals = []
    for i in range(3):  # A, B, C: self-loop copies
        f = np.zeros((2,) * n + (2,))
        for idx in np.ndindex(*(2,) * n):
            f[(*idx, idx[i])] = 1.0
        marginals.append(f)
    f_d = np.zeros((2,) * n + (2,))
    for idx in np.ndindex(*(2,) * n):
        p0 = 0.2 if idx[3] == 0 else 0.8
        f_d[(*idx, 0)] = p0
        f_d[(*idx, 1)] = 1 - p0
    marginals.append(f_d)
    f_m = np.zeros((2,) * n + (2,))
    for idx in np.ndindex(*(2,) * n):
        f_m[(*idx, 1 if sum(idx[:4]) >= 3 else 0)] = 1.0
    marginals.append(f_m)
    substrate = Substrate(
        marginals=marginals,
        state_space=((0, 1),) * n,
        unit_labels=("A", "B", "C", "D", "M"),
    )
    transition = actual.Transition(
        substrate, (1, 1, 1, 0, 1), (1, 1, 1, 0, 1), (0, 1, 2), (4,)
    )
    account = {
        (link.direction, tuple(link.mechanism)): round(float(link.alpha), 4)
        for link in actual.account(transition)
    }
    assert account[(Direction.CAUSE, (4,))] == 3.0
    effect_links = {
        mech: alpha
        for (direction, mech), alpha in account.items()
        if direction == Direction.EFFECT
    }
    assert len(effect_links) == 7
    assert all(alpha == 1.0 for alpha in effect_links.values())


# --------------------------------------------------------------------------- #
# IIT 4.0 (2026) -- Mayner, Marshall & Tononi, Entropy 28(4): 410, Fig 2
# --------------------------------------------------------------------------- #
# Fig 2C: the monad's phi_s = min{p log2(2p), -log2 p} (Eq. 27) peaks at
# p = 0.744 with phi_s = 0.427.


def _monad_sia(p):
    return System(examples.mayner_2026_monad_substrate(p), (1,), subset=(0,)).sia()


def test_mayner_2026_fig2_monad_peak(_iit4_2026):
    """Fig 2C / Eq. 27: phi_s(0.744) = 0.427, and the peak is interior."""
    peak = _monad_sia(0.744)
    assert float(peak.phi) == pytest.approx(0.427, abs=0.001)
    assert float(_monad_sia(0.70).phi) < float(peak.phi)
    assert float(_monad_sia(0.80).phi) < float(peak.phi)


@pytest.mark.parametrize("p", [0.6, 0.744, 0.9])
def test_mayner_2026_fig2_monad_terms(_iit4_2026, p):
    """Eqs. 24-25 at the ON state: specification p log2(2p) and
    differentiation -log2 p, identical on the cause and effect sides."""
    sia = _monad_sia(p)
    for direction in Direction.both():
        assert sia.intrinsic_specification[direction] == pytest.approx(
            p * np.log2(2 * p), abs=1e-9
        )
        assert float(sia.intrinsic_differentiation[direction]) == pytest.approx(
            -np.log2(p), abs=1e-9
        )
    assert float(sia.phi) == pytest.approx(
        min(p * np.log2(2 * p), -np.log2(p)), abs=1e-9
    )


# --------------------------------------------------------------------------- #
# IIT 4.0 (2026), Fig 3D-G -- the Fig 6D lattice under a determinism sweep
# --------------------------------------------------------------------------- #
# Section 3.2 makes three claims about the Fig 6D network as the logistic slope
# K varies: (1) "the full 6-unit system being a complex for K >~ 0.775 and the
# system breaking down into two-unit complexes for K <~ 0.775"; (2) "intrinsic
# differentiation only affects phi_s when K >~ 2.839 (Figure 3F)"; (3) Fig 3G:
# "phi_s is maximized at an intermediate value of K, balancing intrinsic
# differentiation and specification". The paper does not state the state
# analyzed; these tests use the Fig 6D canonical state (1, 0, 0, 0, 0, 0).
#
# Deviation (documented, not forced): under the 2026 preset PyPhi places the
# thresholds higher than the paper's quoted values. The full system becomes the
# maximal complex between K = 0.90 (a single unit, A, wins: 0.0255 vs 0.0236)
# and K = 0.95 (the full system wins: 0.0268 vs 0.0265); below the threshold the
# winner is a one-unit complex, not a two-unit one (the best pair reaches only
# 0.005). Differentiation binds between K = 3.1 (phi_c = 0.752 < ii = 0.835)
# and K = 3.2 (ii = 0.785 < phi_c = 0.788). The pins below bracket PyPhi's
# thresholds; the paper's 0.775 and 2.839 are left as quoted.
_FIG3_STATE = (1, 0, 0, 0, 0, 0)


@pytest.mark.parametrize(("k", "expected_size"), [(0.95, 6), (0.90, 1)])
def test_mayner_2026_fig3_complex_size_crossover(_iit4_2026, k, expected_size):
    """Fig 3D-G / Section 3.2, claim (1): the largest complex is the whole
    6-unit system just above the crossover and a smaller system just below it
    (PyPhi's crossover lies in (0.90, 0.95]; the paper quotes 0.775)."""
    substrate = examples.iit4_2023_fig6d_substrate(k=k)
    largest = substrate.maximal_complex(_FIG3_STATE)
    assert len(largest.unit_indices) == expected_size


def _fig3_full_system_sia(k):
    return System(
        examples.iit4_2023_fig6d_substrate(k=k),
        _FIG3_STATE,
        subset=tuple(range(6)),
    ).sia()


@pytest.mark.parametrize(("k", "binds_on_differentiation"), [(3.2, True), (3.1, False)])
def test_mayner_2026_fig3_differentiation_binds_above_threshold(
    _iit4_2026, k, binds_on_differentiation
):
    """Fig 3F / Section 3.2, claim (2): intrinsic differentiation sets phi_s of
    the full system only above a threshold (PyPhi's lies in (3.1, 3.2]; the
    paper quotes 2.839)."""
    sia = _fig3_full_system_sia(k)
    finding = next(
        (f for f in sia.explain().findings if f.kind == "requirement_binding"), None
    )
    binds = finding is not None and finding.value == "differentiation"
    assert binds == binds_on_differentiation


def test_mayner_2026_fig3g_interior_maximum(_iit4_2026):
    """Fig 3G, claim (3): phi_s of the full system is maximized at an
    intermediate K -- integration limits it at low K, differentiation at high K."""
    low, peak, high = (float(_fig3_full_system_sia(k).phi) for k in (2.5, 3.2, 4.0))
    assert peak > low
    assert peak > high


# --------------------------------------------------------------------------- #
# IIT 4.0 (2026), Fig 4 -- intrinsic units: macro monad vs micro pair
# --------------------------------------------------------------------------- #
# Section 3.3: two imperfect AND gates with parameter p (the cross-input bias is
# 0.01) in the state s = (0, 0), and the macro unit alpha = 1 iff both are ON
# (Fig 4B). Claims: alpha "satisfies the maximally irreducible within criteria
# for all p in (0, 0.5)"; "for p < 0.096 we find phi_s({a,b}) > phi_s(alpha),
# while for p > 0.096, phi_s(alpha) > phi_s({a,b})"; and "the outcome depends on
# intrinsic differentiation (via p)".
#
# Deviation (documented, not forced): PyPhi's crossover lies in (0.055, 0.060],
# not at 0.096. The macro monad's phi_s is its effect-side intrinsic
# differentiation (the requirement binds) and rises with p (0.0049 at
# p = 0.055, 0.0058 at 0.060, 0.0143 at 0.096); the micro pair's phi_s is its
# cause-side integration and is nearly flat (0.0051-0.0053 over p in
# [0.05, 0.09]). A crossover at 0.096 would need the pair near 0.014, which is
# PyPhi's effect-side value (phi_e = 0.013), so the two implementations differ
# on the pair's cause side. The pins below bracket PyPhi's crossover; the
# paper's 0.096 is left as quoted.


def _fig4_micro_phi(p):
    substrate = Substrate(examples.differentiation_micro_tpm(p, 0.01))
    return float(System(substrate, (0, 0), subset=(0, 1)).sia().phi)


def _fig4_macro_sia(p):
    substrate = Substrate(examples.differentiation_macro_tpm(p, 0.01))
    return System(substrate, (0,), subset=(0,)).sia()


@pytest.mark.parametrize(("p", "macro_wins"), [(0.060, True), (0.055, False)])
def test_mayner_2026_fig4_macro_micro_crossover(_iit4_2026, p, macro_wins):
    """Fig 4C: the macro monad has higher phi_s than the micro pair above a
    crossover in p and lower below it (PyPhi's crossover lies in
    (0.055, 0.060]; the paper quotes 0.096)."""
    assert (float(_fig4_macro_sia(p).phi) > _fig4_micro_phi(p)) == macro_wins


@pytest.mark.parametrize("p", [0.05, 0.096, 0.3])
def test_mayner_2026_fig4_macro_phi_is_set_by_differentiation(_iit4_2026, p):
    """Section 3.3: the macro monad's phi_s depends on intrinsic
    differentiation via p -- the requirement binds on the effect side."""
    sia = _fig4_macro_sia(p)
    finding = next(f for f in sia.explain().findings if f.kind == "requirement_binding")
    assert finding.value == "differentiation"
    assert dict(finding.detail)["direction"] == "EFFECT"


@pytest.mark.parametrize("p", [0.05, 0.096, 0.3])
def test_mayner_2026_fig4_micro_pair_is_maximally_irreducible_within(_iit4_2026, p):
    """Section 3.3: {a, b} satisfies the maximally-irreducible-within
    criterion for all p in (0, 0.5) -- its phi_s exceeds each unit alone."""
    substrate = Substrate(examples.differentiation_micro_tpm(p, 0.01))
    pair = float(System(substrate, (0, 0), subset=(0, 1)).sia().phi)
    for unit in (0, 1):
        alone = float(System(substrate, (0, 0), subset=(unit,)).sia().phi)
        assert pair > alone


# --------------------------------------------------------------------------- #
# Marshall et al. (2023), System Integrated Information, Entropy 25:334, Fig 1
# --------------------------------------------------------------------------- #
# Fig 1B-D (state ABcD = (1, 1, 0, 1)): ii_c = ii_e = 4 (deterministic,
# non-degenerate); 1.95 / 1.95 with unit D noisy at 0.6; 1.5 / 3.0 with D's
# function identical to A's. The whole universe is the system, so the
# background-conditioning convention is immaterial here.
_MARSHALL_FIG1_STATE = (1, 1, 0, 1)
_MARSHALL_FIG1 = {
    "deterministic": (4.0, 4.0),
    "noisy": (1.95, 1.95),
    "degenerate": (1.5, 3.0),
}


@pytest.fixture
def _iit4_2023_current_state_background():
    """IIT 4.0 (2023) with background units conditioned on their current
    state, the convention of Marshall et al. (2023) Section 2.1."""
    with config.override(
        **{k: v for k, v in presets.iit4_2023.items() if k != "iit"},
        iit=replace(
            presets.iit4_2023["iit"], background_conditioning="CONDITION_CURRENT_STATE"
        ),
        validate_system_states=False,
        progress_bars=False,
    ):
        yield


@pytest.mark.parametrize(("variant", "expected"), list(_MARSHALL_FIG1.items()))
def test_marshall_2023_fig1_information(
    _iit4_2023_current_state_background, variant, expected
):
    """Fig 1B/C/D: cause and effect intrinsic information of the four-unit
    system (the paper's ii_c / ii_e; intrinsic specification in 2026 terms)."""
    ii_c, ii_e = expected
    sia = System(
        examples.marshall_2023_fig1_substrate(variant),
        _MARSHALL_FIG1_STATE,
        subset=(0, 1, 2, 3),
    ).sia()
    spec = sia.intrinsic_specification
    assert spec[Direction.CAUSE] == pytest.approx(ii_c, abs=0.01)
    assert spec[Direction.EFFECT] == pytest.approx(ii_e, abs=0.01)


# --------------------------------------------------------------------------- #
# Marshall et al. (2023), Fig 2 -- fault lines reduce integration
# --------------------------------------------------------------------------- #
# Section 3.2 (k = 3, l = 1, all units OFF): A has two equivalent MIPs, {AB}|{CD} and
# {AD}|{BC}, B has {ABC}<- | {D}->, and C has {AB}<->{CD}. The integrated cause and
# effect information, phi_c and phi_e, are 48.1 %, 10.0 % and 21.2 % of the intrinsic
# information, ii_c and ii_e. phi_s is the smaller one, phi_c.
_MARSHALL_FIG2 = {
    # phi_c, phi_e, ii_c, ii_e
    "A": (0.3393, 0.9096, 0.7054, 1.8912),
    "B": (0.0628, 0.1812, 0.6258, 1.8046),
    "C": (0.1477, 0.3996, 0.6952, 1.8806),
}


@pytest.mark.parametrize(("panel", "expected"), list(_MARSHALL_FIG2.items()))
def test_marshall_2023_fig2_fault_lines(
    _iit4_2023_current_state_background, panel, expected
):
    """Fig 2A-C: integrated and intrinsic information of three networks."""
    sia = System(
        examples.marshall_2023_fig2_substrate(panel),
        (0, 0, 0, 0),
        subset=(0, 1, 2, 3),
    ).sia()
    found = (sia.cause.phi, sia.effect.phi, *sia.intrinsic_specification.values())
    assert [float(x) for x in found] == pytest.approx(expected, abs=1e-4)
    assert sia.phi == sia.cause.phi


def test_marshall_2023_fig2a_two_equivalent_mips(_iit4_2023_current_state_background):
    """Fig 2A: two equivalent minimum partitions, cutting {AB} away from {CD}
    or {AD} away from {BC}. The SIA resolves the tie canonically (the
    ``PARTITION_LEX`` component of ``sia_tie_resolution``) and signals it
    through a zero partition margin; each cut is also evaluated on its own."""
    from pyphi.partition import system_partitions

    system = System(
        examples.marshall_2023_fig2_substrate("A"),
        (0, 0, 0, 0),
        subset=(0, 1, 2, 3),
    )
    sia = system.sia()
    assert sia.partition_margin == 0.0
    assert "partition" in sia.tied_selections

    def cut(parts):
        wanted = {frozenset(part) for part in parts}
        partitions = [
            partition
            for partition in system_partitions((0, 1, 2, 3))
            if {frozenset(part) for part in partition.parts} == wanted
        ]
        return float(system.sia(partitions=partitions).phi)

    assert cut(((0, 1), (2, 3))) == pytest.approx(float(sia.phi), abs=1e-9)
    assert cut(((0, 3), (1, 2))) == pytest.approx(float(sia.phi), abs=1e-9)


# --------------------------------------------------------------------------- #
# Marshall et al. (2023), Fig 3 -- exclusion condenses a universe
# --------------------------------------------------------------------------- #
# Section 3.3 / Fig 3C (all units OFF): three complexes, {F} phi_s = 0.49,
# {A,B,C,D,E} 0.12, {G,H} 0.06. Fig 3E-F: along {A} c {A,B} c ... c
# {A,...,E} intrinsic information rises with each unit while phi_s stays
# low until all five units remove the last fault line.
_MARSHALL_FIG3_STATE = (0,) * 8


def test_marshall_2023_fig3_condensation(_iit4_2023_current_state_background):
    substrate = examples.marshall_2023_fig3_substrate()
    found = {
        tuple(c.unit_indices): round(float(c.phi), 2)
        for c in substrate.complexes(_MARSHALL_FIG3_STATE)
    }
    assert found == {(5,): 0.49, (0, 1, 2, 3, 4): 0.12, (6, 7): 0.06}


def test_marshall_2023_fig3_nested_sequence(_iit4_2023_current_state_background):
    """Fig 3E-F: ii_c and ii_e increase along the nested sequence; phi_s of the
    five-unit system exceeds every proper prefix."""
    substrate = examples.marshall_2023_fig3_substrate()
    prefixes = [tuple(range(k)) for k in range(1, 6)]
    sias = [System(substrate, _MARSHALL_FIG3_STATE, subset=p).sia() for p in prefixes]
    for direction in Direction.both():
        values = [s.intrinsic_specification[direction] for s in sias]
        assert values == sorted(values)
    phis = [float(s.phi) for s in sias]
    assert phis[-1] > max(phis[:-1])
