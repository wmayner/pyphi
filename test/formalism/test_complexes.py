import numpy as np
import pytest

from pyphi import System
from pyphi import config
from pyphi import examples
from pyphi.conf import presets
from pyphi.formalism import iit3
from pyphi.formalism.iit4 import ces
from pyphi.measures.distribution import resolve_mechanism_measure
from pyphi.measures.distribution import resolve_system_measure
from pyphi.substrate import possible_complexes
from test.conftest import IIT_3_CONFIG
from test.conftest import IIT_4_CONFIG


def test_possible_complexes(s):
    # Under IIT 4.0 every subset of a reachable substrate state is a
    # candidate: the background's past is weighted by its probability given
    # the current state (Eq. 4), so no subset's state is unreachable.
    assert list(possible_complexes(s.substrate, s.state)) == [
        System(s.substrate, s.state, subset=indices)
        for indices in [(0, 1, 2), (1, 2), (0, 2), (0, 1), (2,), (1,), (0,)]
    ]


class TestComplexesIIT30:
    """Substrate complexes under the full IIT 3.0 preset."""

    @pytest.fixture(autouse=True)
    def _apply_iit30_config(self):
        with IIT_3_CONFIG:
            yield

    def test_irreducible_sias_standard(self, s):
        """Test ``irreducible_sias`` for standard substrate (IIT 3.0).

        Under IIT 3.0 with ``DIRECTED_BI`` system partitions, the standard
        ``s`` fixture has exactly three irreducible candidate systems
        (|big_phi| > 0). Verify their phi values, node indices, and
        ordering (iteration in :func:`possible_complexes` order, not
        phi-sorted). These are the PyPhi 1.x values: the ``iit3`` preset
        conditions background units at their current state, so the
        ``(0, 2)`` proper subset (background ``{1}``) reproduces the
        published result rather than the causally-marginalized one.
        """
        sias = s.substrate.irreducible_sias(s.state)
        assert len(sias) == 3
        nodes_and_phis = [(c.unit_indices, float(c.phi)) for c in sias]
        expected = [
            ((0, 1, 2), 2.3125),
            ((1, 2), 1.0),
            ((0, 2), 1.0),
        ]
        for (got_nodes, got_phi), (exp_nodes, exp_phi) in zip(
            nodes_and_phis, expected, strict=True
        ):
            assert got_nodes == exp_nodes
            assert got_phi == pytest.approx(exp_phi, rel=1e-6)

    def test_irreducible_sias_standard_marginalized_background(self, s):
        """The same complex search under Eq. 4 causal marginalization: the
        ``(0, 2)`` candidate's phi differs from the conditioned convention
        (the ``(1, 2)`` candidate's value coincides across conventions)."""
        # Deliberate off-preset variant (IIT 3.0 constrains the background
        # convention), so it opts out of config validation.
        with config.override(
            background_conditioning="CAUSAL_MARGINALIZATION", validate_config=False
        ):
            sias = s.substrate.irreducible_sias(s.state)
        assert len(sias) == 3
        nodes_and_phis = {c.unit_indices: float(c.phi) for c in sias}
        assert nodes_and_phis[(0, 1, 2)] == pytest.approx(2.3125)
        assert nodes_and_phis[(1, 2)] == pytest.approx(1.0)
        assert nodes_and_phis[(0, 2)] == pytest.approx(0.5)

    def test_complexes_standard(self, s):
        """Test ``complexes`` (non-overlapping maxima) for standard substrate.

        Greedy condensation over the three irreducible systems
        ``[(0,1,2):2.3125, (1,2):1.0, (0,2):1.0]`` accepts ``(0,1,2)`` first
        (highest phi), then rejects both overlapping candidates, leaving
        a single complex — the full substrate.
        """
        cx = s.substrate.complexes(s.state)
        assert len(cx) == 1
        assert cx[0].unit_indices == (0, 1, 2)
        assert float(cx[0].phi) == pytest.approx(2.3125, rel=1e-6)

    def test_all_sias_standard(self, s):
        """Test ``all_sias`` for standard substrate (IIT 3.0).

        Iterates over ``possible_complexes`` (not all ``2**n - 1`` subsets),
        so for the standard ``s`` fixture it returns 5 systems with phi
        values ``[0.0, 0.0, 1.0, 1.0, 2.3125]`` — exactly three of which
        are irreducible. These are the PyPhi 1.x values (see
        ``test_irreducible_sias_standard``).
        """
        sias = s.substrate.all_sias(s.state)
        assert len(sias) == 5
        phis = sorted(float(c.phi) for c in sias)
        assert phis == pytest.approx([0.0, 0.0, 1.0, 1.0, 2.3125], rel=1e-6)
        assert sum(1 for phi in phis if phi > 0) == 3

    def test_maximal_complex(self, s):
        """Test ``maximal_complex`` for standard substrate (IIT 3.0)."""
        major = s.substrate.maximal_complex(s.state)
        assert float(major.phi) == pytest.approx(2.3125, rel=1e-6)
        assert major.unit_indices == (0, 1, 2)

    def test_all_complexes_parallelization(self, s):
        """Parallel and serial ``all_sias`` must produce identical results."""
        with config.override(parallel=False, progress_bars=False):
            serial = s.substrate.all_sias(s.state)
        with config.override(parallel=True, progress_bars=False):
            parallel = s.substrate.all_sias(s.state)
        assert sorted(serial, key=lambda x: x.phi) == sorted(
            parallel, key=lambda x: x.phi
        )

    def test_complexes_are_complex_objects_iit3(self, s):
        from pyphi.models.complex import Complex

        cx = s.substrate.complexes(s.state)
        assert isinstance(cx, tuple)
        assert len(cx) == 1
        assert isinstance(cx[0], Complex)
        assert cx[0].is_maximal is True
        assert cx[0].unit_indices == (0, 1, 2)

    def test_complexes_excluded_iit3(self, s):
        # The single complex (0,1,2) excludes the overlapping lower-phi
        # irreducible candidates (1,2):1.0 and (0,2):1.0.
        cx = s.substrate.complexes(s.state)
        assert {e.unit_indices for e in cx[0].excluded} == {(1, 2), (0, 2)}

    def test_maximal_complex_null_object_iit3(self, s):
        from pyphi.models.complex import Complex

        mc = s.substrate.maximal_complex(s.state, candidates=[])
        assert isinstance(mc, Complex)
        assert bool(mc) is False
        assert mc.unit_indices == ()


class TestSiaCesConsistencyIIT30:
    """``iit3.sia(s).ces`` must equal ``iit3.ces(s)`` for every canonical
    substrate.

    ``iit3.sia`` builds the unpartitioned CES internally and attaches it to
    the returned ``SystemIrreducibilityAnalysis``. That CES must be the same
    object the standalone ``iit3.ces`` would compute for the same system.
    A divergence indicates the SIA's internal CES-building path is using a
    different mechanism set, partition scheme, measure, or parallel dispatch
    than the public ``ces()`` function.
    """

    @pytest.mark.parametrize(
        ("substrate_factory", "state"),
        [
            (examples.basic_substrate, (1, 0, 0)),
            (examples.xor_substrate, (0, 0, 0)),
            (examples.rule110_substrate, (1, 0, 1)),
            (examples.grid3_substrate, (1, 0, 0)),
        ],
        ids=["basic", "xor", "rule110", "grid3"],
    )
    def test_sia_ces_matches_standalone_ces(self, substrate_factory, state):
        """iit3.sia and iit3.ces produce the same SIA phi for the same system."""
        with config.override(**presets.iit3, progress_bars=False):
            substrate = substrate_factory()
            system = System(substrate, state, subset=substrate.unit_indices)
            ces_sia_phi = iit3.ces(system).sia.phi
            direct_sia_phi = iit3.sia(system).phi
        assert ces_sia_phi == direct_sia_phi, (
            f"iit3.ces(s).sia.phi diverged from iit3.sia(s).phi for "
            f"{substrate_factory.__name__} {state}: {ces_sia_phi} vs {direct_sia_phi}"
        )


# IIT 4.0 Golden Tests
# ~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~
#
# These tests validate the current IIT 4.0 behavior using new_big_phi.ces().


class TestCauseEffectStructureIIT40:
    """Golden tests for IIT 4.0 phi_structure computation.

    These tests validate the phi_structure function under IIT 4.0 defaults.
    """

    @pytest.fixture(autouse=True)
    def _pin_iit4_2023(self):
        with IIT_4_CONFIG:
            yield

    def _measure_kwargs(self):
        return {
            "system_measure": resolve_system_measure(
                config.formalism.iit.system_phi_measure
            ),
            "specification_measure": resolve_mechanism_measure(
                config.formalism.iit.specification_measure
            ),
        }

    def test_phi_structure_basic(self, s):
        """Golden test: phi_structure for basic system (IIT 4.0)."""
        result = ces(s, **self._measure_kwargs())

        # Golden values computed with IIT 4.0 defaults; the S1 cascade's
        # largest-congruent-purview selection gives mechanism (2,) the (0, 1)
        # effect purview, which supports one relation (Φ = 1.125 = Σφ_d 1.0
        # + Σφ_r 0.125).
        assert result.big_phi == pytest.approx(1.125, rel=1e-6)
        assert len(result.distinctions) == 2
        assert result.relations.num_relations() == 1

    def test_phi_structure_system_creation(self):
        """Golden test: phi_structure with explicit system (IIT 4.0).

        Constructs the standard system explicitly (rather than via the
        ``s`` fixture) and verifies phi_structure returns the same big_phi
        and distinction count as :meth:`test_phi_structure_basic`.
        """
        substrate = examples.basic_substrate()
        state = (1, 0, 0)
        system = System(substrate, state)

        result = ces(system, **self._measure_kwargs())

        assert result.big_phi == pytest.approx(1.125, rel=1e-6)
        assert len(result.distinctions) == 2
        assert result.relations.num_relations() == 1


class TestSubstrateMethodsIIT40:
    """Substrate-level method coverage under IIT 4.0.

    Exercises the unified substrate-method API (``all_sias``,
    ``irreducible_sias``, ``complexes``, ``maximal_complex``) which
    previously had no IIT 4.0 condensation entry point.
    """

    @pytest.fixture(autouse=True)
    def _pin_iit4_2023(self):
        with IIT_4_CONFIG:
            yield

    @staticmethod
    def _indices(sia):
        from pyphi.condensation import _sia_unit_indices

        return _sia_unit_indices(sia)

    def test_substrate_complexes_invariants(self, s):
        """``substrate.complexes(state)`` returns non-overlapping local maxima.

        Asserts the structural invariants every complexes list must
        satisfy under either formalism: positive phi, descending order,
        and pairwise-disjoint node sets.
        """
        cx = s.substrate.complexes(s.state)
        # Phi values positive and non-increasing.
        for c in cx:
            assert float(c.phi) > 0
        phis = [float(c.phi) for c in cx]
        assert phis == sorted(phis, reverse=True)
        # Pairwise-disjoint node indices.
        seen: set[int] = set()
        for c in cx:
            indices = self._indices(c)
            assert indices is not None
            nodes = set(indices)
            assert nodes.isdisjoint(seen)
            seen.update(nodes)

    def test_substrate_maximal_complex_matches_complexes_head(self, s):
        """``maximal_complex`` agrees with the head of ``complexes``."""
        cx = s.substrate.complexes(s.state)
        maximal = s.substrate.maximal_complex(s.state)
        if cx:
            assert self._indices(maximal) == self._indices(cx[0])
            assert float(maximal.phi) == pytest.approx(float(cx[0].phi), rel=1e-9)

    def test_dual_and_xor_substrate_exclusion_cascade(self):
        """``dual_and_xor`` in state ``(1,0,1,0)`` exercises the IIT 4.0
        substrate-exclusion cascade across two φ_s tiers with disjoint
        complexes plus overlap-filtering.

        ``irreducible_sias`` returns four candidates: two 2-node systems
        at ``φ_s=2.0`` over the disjoint pairs ``(0,1)`` and ``(2,3)``,
        and two single-node systems at ``φ_s=1.0`` over ``(1,)`` and
        ``(3,)``. The cascade:

        - Accepts both 2-node systems at the top tier (disjoint, no
          Composition escalation needed).
        - Filters out both single-node systems at the lower tier
          because their units overlap the already-accepted complexes.

        Asserts the algorithm yields exactly the two 2-node complexes.
        """
        from test.example_substrates import dual_and_xor_substrate

        substrate = dual_and_xor_substrate()
        state = (1, 0, 1, 0)
        cx = substrate.complexes(state)
        assert len(cx) == 2
        node_index_sets = {tuple(sorted(c.unit_indices)) for c in cx}
        assert node_index_sets == {(0, 1), (2, 3)}
        for c in cx:
            assert float(c.phi) == pytest.approx(2.0, rel=1e-6)

    def test_substrate_all_sias_superset_of_irreducible(self, s):
        """``all_sias`` is a superset of ``irreducible_sias``."""
        all_ = s.substrate.all_sias(s.state)
        irr = s.substrate.irreducible_sias(s.state)

        def _key(c):
            indices = self._indices(c)
            assert indices is not None
            return tuple(indices)

        all_nodes = {_key(c) for c in all_}
        irr_nodes = {_key(c) for c in irr}
        assert irr_nodes.issubset(all_nodes)
        # Irreducible ones have phi > 0.
        for c in irr:
            assert float(c.phi) > 0


def test_iit3_ces_returns_cause_effect_structure(s):
    """iit3.ces returns a CauseEffectStructure with sia, distinctions, and
    NullRelations.
    """
    from pyphi.models.ces import CauseEffectStructure
    from pyphi.relations import NullRelations

    with config.override(**presets.iit3):
        result = iit3.ces(s)

    assert isinstance(result, CauseEffectStructure)
    assert result.sia is not None
    assert isinstance(result.relations, NullRelations)
    assert result.relations.num_relations() == 0
    assert result.distinctions is not None


def test_iit3_sia_carries_unpartitioned_distinctions(s):
    """IIT 3.0 SIA exposes both unpartitioned and partitioned distinctions.

    ``distinctions`` is the unpartitioned cause-effect structure (computed in
    the course of the big-phi analysis); ``partitioned_distinctions`` is the
    MIP-cut structure. The SIA does not expose ``ces``, ``substrate``, or
    ``partitioned_ces``.
    """
    with config.override(**presets.iit3):
        sia = iit3.sia(s)

    assert not hasattr(sia, "ces"), "no sia.ces; use sia.distinctions"
    assert not hasattr(sia, "substrate"), (
        "sia.substrate removed; callers hold it externally"
    )
    assert not hasattr(sia, "partitioned_ces"), "renamed to partitioned_distinctions"

    assert hasattr(sia, "distinctions"), "unpartitioned CES attached to the SIA"
    assert sia.distinctions is not None
    assert hasattr(sia, "partitioned_distinctions"), "compute receipt of the MIP"
    assert sia.partitioned_distinctions is not None


def test_iit3_partitions_with_the_same_phi_have_complete_analyses():
    with config.override(**presets.iit3):
        sia = iit3.sia(examples.rule110_system())
    assert [float(tie.phi) for tie in sia.ties] == pytest.approx([1.357083] * 3)
    assert len({tie.partition for tie in sia.ties}) == 3
    assert sum(tie is sia for tie in sia.ties) == 1
    assert sia.distinctions and sia.runner_up and sia.system_fingerprint
    for tie in sia.ties:
        assert tie.ties is sia.ties
        assert tie.distinctions is sia.distinctions
        assert tie.runner_up == sia.runner_up
        assert tie.system_fingerprint == sia.system_fingerprint


def test_iit3_ces_reuses_sia_distinctions(s):
    """``ces`` reuses the SIA's unpartitioned distinctions rather than recomputing."""
    from unittest.mock import patch

    with config.override(**presets.iit3):
        sia = iit3.sia(s)
        assert sia.distinctions is not None

        with patch.object(iit3, "_compute_distinctions") as mock_compute:
            result = iit3.ces(s, sia=sia)

    mock_compute.assert_not_called()
    assert result.distinctions is not None
    assert list(result.distinctions.mechanisms) == list(sia.distinctions.mechanisms)


class TestComplexWrapperIIT40:
    """complexes() returns Complex objects under IIT 4.0."""

    @pytest.fixture(autouse=True)
    def _pin_iit4_2023(self):
        with IIT_4_CONFIG:
            yield

    def test_complexes_are_complex_objects(self, s):
        from pyphi.models.complex import Complex

        cx = s.substrate.complexes(s.state)
        assert isinstance(cx, tuple)
        assert all(isinstance(c, Complex) for c in cx)

    def test_exactly_one_is_maximal(self, s):
        cx = s.substrate.complexes(s.state)
        assert sum(1 for c in cx if c.is_maximal) == 1
        assert cx[0].is_maximal is True

    def test_dual_and_xor_excluded_records(self):
        from test.example_substrates import dual_and_xor_substrate

        substrate = dual_and_xor_substrate()
        cx = substrate.complexes((1, 0, 1, 0))
        assert {tuple(sorted(c.unit_indices)) for c in cx} == {(0, 1), (2, 3)}
        by_units = {tuple(sorted(c.unit_indices)): c for c in cx}
        # The single-node candidates (1,) and (3,) are excluded by the
        # 2-node complexes they overlap.
        assert {e.unit_indices for e in by_units[(0, 1)].excluded} == {(1,)}
        assert {e.unit_indices for e in by_units[(2, 3)].excluded} == {(3,)}


class TestMaximalComplexWrapperIIT40:
    """maximal_complex() returns a Complex (null-object when empty)."""

    @pytest.fixture(autouse=True)
    def _pin_iit4_2023(self):
        with IIT_4_CONFIG:
            yield

    def test_maximal_complex_is_complex(self, s):
        from pyphi.models.complex import Complex

        mc = s.substrate.maximal_complex(s.state)
        assert isinstance(mc, Complex)
        assert mc.is_maximal is True
        assert mc.unit_indices == s.substrate.complexes(s.state)[0].unit_indices

    def test_maximal_complex_null_object(self, s):
        from pyphi.models.complex import Complex

        # Forcing an empty candidate set yields no complexes.
        mc = s.substrate.maximal_complex(s.state, candidates=[])
        assert isinstance(mc, Complex)
        assert bool(mc) is False
        assert mc.unit_indices == ()
        assert float(mc.phi) == 0.0
        assert mc.is_maximal is True
        assert mc.excluded == ()


def test_all_sias_forces_ordered_map_reduce(s, monkeypatch):
    """Candidate order must be preserved: downstream tie resolution is
    input-order-dependent, so worker-completion order would make the
    reported major complex nondeterministic under ties."""
    from pyphi import parallel as pyphi_parallel

    captured_reduce = {}
    captured_fold = {}
    real_map_reduce = pyphi_parallel.map_reduce
    real_map_fold = pyphi_parallel.map_fold

    def capturing_map_reduce(*args, **kwargs):
        captured_reduce.update(kwargs)
        return real_map_reduce(*args, **kwargs)

    def capturing_map_fold(*args, **kwargs):
        captured_fold.update(kwargs)
        return real_map_fold(*args, **kwargs)

    monkeypatch.setattr(pyphi_parallel, "map_reduce", capturing_map_reduce)
    monkeypatch.setattr(pyphi_parallel, "map_fold", capturing_map_fold)
    with IIT_4_CONFIG:
        s.substrate.all_sias(s.state)
        s.substrate.complexes(s.state)
    assert captured_reduce.get("ordered") is True
    assert captured_fold.get("ordered") is True


def test_complex_equal_objects_hash_equal(s):
    """a == b must imply hash(a) == hash(b), including when explicit
    unit_indices (the macro-complex micro footprint) differ from the SIA's."""
    from pyphi.models.complex import Complex

    with IIT_4_CONFIG:
        sia = s.sia()
    a = Complex(sia, s.substrate, is_maximal=True, unit_indices=(0, 1))
    same = Complex(sia, s.substrate, is_maximal=True, unit_indices=(0, 1))
    other_units = Complex(sia, s.substrate, is_maximal=True, unit_indices=(1, 2))
    assert a == same
    assert hash(a) == hash(same)
    # Same SIA over different micro constituents is a different complex.
    assert a != other_units


def test_congruence_resolution_maximizes_structure_phi():
    """Tied distinction readings resolve to the Φ-maximal combination.

    Per Albantakis et al. 2023 S1, ties in φ_d "may be resolved at the
    level of the cause-effect structure, by selecting the [reading] that
    maximizes the system's structure integrated information Φ". On this
    substrate the purview-size proxy for that rule selects a reading
    combination whose structure has Φ = 2.411466; the joint Φ-maximal
    combination attains 2.649812 (state (1, 0, 0)) and 4.447465 over 8
    combinations (state (1, 1, 1)).
    """
    import numpy as np

    from pyphi.substrate import Substrate

    tpm = np.array(
        [
            [1, 0, 0],
            [0, 1, 1],
            [1, 1, 1],
            [1, 0, 1],
            [1, 1, 1],
            [0, 1, 1],
            [0, 1, 1],
            [0, 0, 0],
        ],
        dtype=float,
    )
    with config.override(
        **presets.by_name["IIT_4_0_2026"],
        parallel=False,
        progress_bars=False,
        validate_system_states=False,
    ):
        substrate = Substrate(tpm)
        for state, expected in [((1, 0, 0), 2.649812), ((1, 1, 1), 4.447465)]:
            result = ces(
                System(substrate, state),
                system_measure=resolve_system_measure(
                    config.formalism.iit.system_phi_measure
                ),
                specification_measure=resolve_mechanism_measure(
                    config.formalism.iit.specification_measure
                ),
            )
            assert float(result.big_phi) == pytest.approx(expected, abs=1e-6)


def _mirror_symmetric_substrate(c_reliability=0.9):
    """A 3-unit substrate invariant under swapping A and C: A = OR(A, B),
    C = OR(C, B), B = OR(A, C), each with reliability 0.9. The candidates
    {A, B} and {B, C} are mirror images, so they tie in phi_s and in Phi.
    ``c_reliability`` breaks the symmetry when set away from 0.9."""
    from pyphi.substrate import Substrate

    def f_a(a, b, c):
        return 0.9 if (a or b) else 0.1

    def f_b(a, b, c):
        return 0.9 if (a or c) else 0.1

    def f_c(a, b, c):
        return c_reliability if (c or b) else 1 - c_reliability

    marginals = []
    for f in (f_a, f_b, f_c):
        factor = np.zeros((2, 2, 2, 2))
        for state in np.ndindex(2, 2, 2):
            p_on = f(*state)
            factor[(*state, 1)] = p_on
            factor[(*state, 0)] = 1 - p_on
        marginals.append(factor)
    return Substrate(
        marginals=marginals, state_space=((0, 1),) * 3, unit_labels=("A", "B", "C")
    )


class TestS1TerminalTieBranch:
    """Albantakis et al. (2023) S1 Text: overlapping systems tied in phi_s and
    then in Phi do not comply with exclusion; neither is a complex and the
    next best unique system is chosen."""

    def test_mirror_tied_pair_fails_exclusion_end_to_end(self):
        substrate = _mirror_symmetric_substrate()
        state = (0, 0, 0)
        with config.override(**presets.iit4_2023, validate_system_states=False):
            ab = System(substrate, state, subset=(0, 1)).sia()
            bc = System(substrate, state, subset=(1, 2)).sia()
            abc = System(substrate, state, subset=(0, 1, 2)).sia()
            # The construction really does tie, at the top phi_s tier.
            assert float(ab.phi) == pytest.approx(float(bc.phi), abs=1e-12)
            assert float(ab.phi) > float(abc.phi) > 0
            complexes = substrate.complexes(state)
        # Neither tied pair is a complex; the next best unique system, the
        # whole substrate, is.
        assert [tuple(c.unit_indices) for c in complexes] == [(0, 1, 2)]
        (whole,) = complexes
        assert float(whole.phi) == pytest.approx(float(abc.phi))
        # Both pairs appear among the whole system's exclusions with a
        # higher phi_s than the accepted complex: they lost on exclusion,
        # not on integration.
        excluded = {tuple(e.unit_indices): e.phi for e in whole.excluded}
        assert excluded[(0, 1)] == pytest.approx(float(ab.phi))
        assert excluded[(1, 2)] == pytest.approx(float(bc.phi))
        assert excluded[(0, 1)] > float(whole.phi)
        # The dropped tie clique is surfaced directly on complexes.ties.
        assert len(complexes.ties) == 1
        assert [c.unit_indices for c in complexes.ties[0]] == [(0, 1), (1, 2)]
        assert all(c.phi == pytest.approx(float(ab.phi)) for c in complexes.ties[0])

    def test_empty_complexes_still_surfaces_failed_cliques_and_round_trips(self):
        """When the only irreducible candidates tie at φₛ and Φ and fail
        exclusion, ``substrate.complexes()`` is empty (tuple-compatible) yet
        records the dropped clique on ``.ties``, displays it, and preserves
        it across serialization and pickling."""
        import pickle

        import pyphi
        from pyphi import serialize
        from pyphi.models.complex import Complexes

        # Three units: each is ON if at least one other unit is ON (noise 0.1).
        states = list(pyphi.utils.all_states(3))
        tpm = np.array(
            [
                [
                    0.9 if (b or c) else 0.1,
                    0.9 if (a or c) else 0.1,
                    0.9 if (a or b) else 0.1,
                ]
                for a, b, c in states
            ]
        )
        substrate = pyphi.Substrate(tpm)
        with config.override(**presets.iit4_2026, progress_bars=False):
            empty = substrate.complexes((1, 0, 0), parallel=False)
            lower = substrate.complexes((0, 0, 0), parallel=False)

        assert isinstance(empty, Complexes)
        assert isinstance(empty, tuple)
        assert empty == ()
        assert not empty
        assert not empty.maximal_complex
        assert len(empty.ties) == 1
        assert [c.unit_indices for c in empty.ties[0]] == [(0, 1), (0, 2)]
        assert all(c.phi == pytest.approx(0.270621, abs=1e-5) for c in empty.ties[0])
        assert "Unresolved ties" in str(empty)
        assert "0,1 | 0,2" in str(empty)
        assert empty.to_pandas().empty

        # Lower-tier survivor alongside a higher-φₛ failed clique.
        assert [c.unit_indices for c in lower] == [(0, 1, 2)]
        assert lower.maximal_complex == lower[0]
        assert len(lower.ties) == 1
        assert [c.unit_indices for c in lower.ties[0]] == [(0, 1), (0, 2), (1, 2)]
        assert lower.ties[0][0].phi > float(lower[0].phi)
        assert len(lower.to_pandas()) == 1

        # Serialization and pickle preserve .ties while keeping tuple compatibility.
        for fmt in ("json", "msgpack"):
            for obj in (empty, lower):
                restored = serialize.loads(serialize.dumps(obj, format=fmt), format=fmt)
                assert isinstance(restored, Complexes)
                assert isinstance(restored, tuple)
                assert restored == obj
                assert restored.ties == obj.ties
        assert pickle.loads(pickle.dumps(empty)) == empty
        assert pickle.loads(pickle.dumps(empty)).ties == empty.ties
        assert empty != Complexes((), ties=())
