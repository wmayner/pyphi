"""The settings used, reported, and replayed by an analysis must agree."""

from copy import copy
from dataclasses import fields
from dataclasses import replace
from functools import wraps

import pytest

from pyphi import Direction
from pyphi import Substrate
from pyphi import System
from pyphi import analyze
from pyphi import config
from pyphi import examples
from pyphi import iit4_2026
from pyphi import serialize
from pyphi.conf.formalism import IITConfig
from pyphi.exceptions import ConfigurationError
from pyphi.formalism import FORMALISM_REGISTRY
from pyphi.formalism import iit3
from pyphi.formalism import iit4
from pyphi.measures.distribution import resolve_mechanism_measure
from pyphi.measures.distribution import resolve_system_measure
from pyphi.models.complex import Complex
from pyphi.models.complex import ExcludedCandidate
from pyphi.models.distinctions import UnresolvedDistinctions
from test.conftest import IIT_3_CONFIG
from test.conftest import IIT_4_CONFIG
from test.conftest import skip_if_no_emd_backend

GID = "GENERALIZED_INTRINSIC_DIFFERENCE"
II = "INTRINSIC_INFORMATION"


@pytest.fixture
def system():
    # Here the 2026 requirement binds, so changing the system measure
    # changes the answer as well as its description.
    with config.override(**iit4_2026, parallel=False, progress_bars=False):
        yield System(examples.iit4_2023_fig1a_substrate(), (0, 1, 1), subset=(0, 1))


@pytest.mark.parametrize(
    "preset,measure,effective",
    [("iit4_2026", GID, "IIT_4_0_2023"), ("iit4_2023", II, "IIT_4_0_2026")],
)
@pytest.mark.parametrize("format", ["json", "msgpack"])
def test_measure_override_round_trip(system, preset, measure, effective, format):
    before = config.snapshot()
    default = system.sia(formalism=preset)
    result = system.sia(formalism=preset, system_measure=measure)
    assert config.snapshot() == before
    assert result.phi != pytest.approx(default.phi)
    assert result == system.sia(formalism=effective)
    changes = default.diff(result).config_diff
    assert changes["formalism.iit.system_phi_measure"][1] == measure
    assert changes["formalism.iit.version"][1] == effective
    assert all(tie.config == result.config for tie in result.ties)
    loaded = serialize.loads(serialize.dumps(result, format=format), format=format)
    assert loaded.config == result.config
    assert any(f.kind == "requirement_binding" for f in loaded.explain().findings) == (
        measure == II
    )
    with config.override(loaded.config):
        assert system.sia() == loaded


def test_overrides_keep_unrelated_scientific_settings(system):
    with config.override(precision=11, shortcircuit_sia=False):
        before = config.snapshot()
        result = system.substrate.sia(
            system.state,
            subset=system.unit_indices,
            system_measure=resolve_system_measure(GID),
            specification_measure=II,
            partition_scheme="DIRECTED_BIPARTITION",
        )
        assert config.snapshot() == before
    assert result.config.formalism.iit == replace(
        before.formalism.iit,
        version="IIT_4_0_2023",
        system_phi_measure=GID,
        specification_measure=II,
        system_partition_scheme="DIRECTED_BIPARTITION",
    )
    assert result.config.numerics == before.numerics
    with config.override(result.config):
        assert result == system.sia()


def test_raw_and_registered_calls_record_effective_settings(system):
    formalism = FORMALISM_REGISTRY["IIT_4_0_2026"]
    measures = {
        "system_measure": resolve_system_measure(GID),
        "specification_measure": resolve_mechanism_measure(II),
    }
    for call in (formalism.evaluate_system, iit4.sia):
        result = call(system, **measures)
        assert result.config.formalism.iit.version == "IIT_4_0_2023"
        assert result.config.formalism.iit.specification_measure == II
    for call in (formalism.build_ces, iit4.ces):
        ces = call(
            system, **measures, sia_kwargs={"partition_scheme": "DIRECTED_BIPARTITION"}
        )
        assert ces.config == ces.sia.config
        assert ces.config.formalism.iit.system_partition_scheme == "DIRECTED_BIPARTITION"
        assert ces.config.formalism.iit.version == "IIT_4_0_2023"
        with config.override(ces.config):
            assert system.ces() == ces


def test_specification_alias_is_preserved_and_interchangeable(system):
    analysis = system.sia(specification_measure="INTRINSIC_SPECIFICATION")
    assert (
        analysis.config.formalism.iit.specification_measure == "INTRINSIC_SPECIFICATION"
    )
    assert system.ces(sia=analysis) == system.ces()
    with config.override(analysis.config):
        assert system.sia().config == analysis.config


@pytest.mark.parametrize("argument", ["system_measure", "specification_measure"])
def test_measure_cannot_borrow_a_different_registered_name(system, argument):
    gid = resolve_system_measure(GID)

    @wraps(gid)
    def wrapped(*args, **kwargs):
        return gid(*args, **kwargs)

    wrapped.name = II
    with pytest.raises(ValueError, match=rf"{argument}.*registered"):
        system.sia(**{argument: wrapped})
    with config.override(validate_config=False):
        system.sia(**{argument: wrapped})


def test_pinned_background_is_recorded_and_replayable(system):
    pin = "CONDITION_CURRENT_STATE"
    pinned = replace(system, background_conditioning=pin)
    ces = pinned.ces()
    assert ces.config.formalism.iit.background_conditioning == pin
    assert ces.sia.config == ces.config
    assert pinned.sia().config == ces.sia.config
    with config.override(ces.config):
        assert system.ces() == ces


def test_direct_distinction_queries_apply_pins_and_measure_to_all_stages(system):
    pinned = replace(system, background_conditioning="CONDITION_CURRENT_STATE")
    before = config.snapshot()
    resolved = iit4.congruent_distinctions(
        pinned, specification_measure=resolve_mechanism_measure(II)
    )
    assert config.snapshot() == before
    with config.override(specification_measure=II):
        expected = pinned.distinctions()
    assert resolved.config == expected.config
    assert resolved == expected


@pytest.mark.parametrize("method", ["sia", "ces", "distinctions", "all_distinctions"])
def test_iit3_rejects_incompatible_pin(system, method):
    pinned = replace(system, background_conditioning="CAUSAL_MARGINALIZATION")
    with pytest.raises(ConfigurationError, match="background_conditioning"):
        getattr(pinned, method)(formalism="iit3")


def test_reuse_compares_against_requested_version(system):
    with IIT_4_CONFIG:
        sia = system.sia()
        expected = system.ces()
    assert system.ces(formalism="iit4_2023", sia=sia) == expected
    with pytest.raises(ValueError, match=r"sia.*IIT_4_0_2023.*IIT_4_0_2026"):
        system.ces(sia=sia)
    with pytest.raises(ValueError, match=r"sia.*IIT_4_0_2026.*IIT_4_0_2023"):
        system.ces(formalism="iit4_2023", sia=system.sia())


@pytest.mark.parametrize("direction", Direction.both())
def test_one_direction_sia_cannot_resolve_congruence(system, direction):
    one_side = system.sia(directions=[direction])
    both = system.sia().system_state
    replay = system.sia(directions=[direction], system_state=both)
    assert replay == one_side
    # Older results could still carry the unrequested specified state.
    for candidate in (one_side, replay, replace(one_side, system_state=both)):
        with pytest.raises(ValueError, match=r"both.*cause.*effect"):
            system.ces(sia=candidate)


@pytest.mark.parametrize(
    "tpm,direction,settings",
    [
        ([(0, 0), (0, 1), (1, 0), (1, 0)], Direction.EFFECT, IIT_4_CONFIG),
        (
            [(1, 0), (0, 1), (0, 1), (1, 0)],
            Direction.CAUSE,
            config.override(**iit4_2026, parallel=False, progress_bars=False),
        ),
    ],
)
def test_replay_of_one_direction_does_not_escalate_to_composition(
    tpm, direction, settings
):
    # Both systems have a tied cause. A complete input used to invoke a
    # two-sided tie breaker and turn positive one-direction results into zero.
    with settings:
        system = System(Substrate(tpm), (1, 0))
        both = system.sia().system_state
        assert len(both.cause.ties) == 2
        fresh = system.sia(directions=[direction])
        replay = system.sia(directions=[direction], system_state=both)
        assert fresh
        assert replay == fresh


# Another value of each setting that a result must share with the analysis that uses it.
OTHER_VALUES = {
    "precision": 8,
    "mechanism_phi_measure": II,
    "system_phi_measure": GID,
    "specification_measure": II,
    "ces_measure": "EMD",
    "iit.mechanism_partition_scheme": "JOINT_BIPARTITION",
    "system_partition_scheme": "DIRECTED_BIPARTITION",
    "system_partition_include_total": True,
    "distinction_phi_normalization": "NONE",
    "background_conditioning": "CONDITION_CURRENT_STATE",
    "assume_partitions_cannot_create_new_concepts": True,
    "shortcircuit_sia": False,
    "single_micro_units_with_selfloops_have_phi": False,
    "state_tie_resolution": "NORMALIZED_PHI",
    "mip_tie_resolution": ("NORMALIZED_PHI", "PHI"),
    "purview_tie_resolution": ("PHI", "PURVIEW_SIZE"),
    "sia_tie_resolution": ("NORMALIZED_PHI", "PHI"),
}
# These don't change the distinctions, so only an analysis of the system has to share them.
ONLY_FOR_THE_SYSTEM = {
    "system_phi_measure",
    "ces_measure",
    "system_partition_scheme",
    "system_partition_include_total",
    "assume_partitions_cannot_create_new_concepts",
    "single_micro_units_with_selfloops_have_phi",
    "sia_tie_resolution",
}


@pytest.mark.parametrize("setting", OTHER_VALUES)
def test_results_with_other_settings_are_not_reused(system, setting):
    sia, distinctions = system.sia(), system.distinctions()
    name = setting.removeprefix("iit.")
    with config.override({setting: OTHER_VALUES[setting]}, validate_config=False):
        with pytest.raises(ValueError, match=name):
            system.ces(sia=sia)
        if name not in ONLY_FOR_THE_SYSTEM:
            with pytest.raises(ValueError, match=name):
                system.ces(distinctions=distinctions)


def test_every_option_is_compared_or_may_differ():
    """If an option is new, decide which of the two it is."""
    compared = {setting.removeprefix("iit.") for setting in OTHER_VALUES} - {"precision"}
    # For the version, see test_reuse_compares_against_requested_version.
    may_differ = {"mip_search", "relation_computation", "shortcircuit_distinctions"}
    options = {field.name for field in fields(IITConfig)}
    assert options == compared | may_differ | {"version"}


def test_can_change_execution_options_and_search_when_reusing(system):
    with config.override(mip_search="UPPER_BOUND", precision=10):
        sia = system.sia()
    with config.override(precision=10, relation_computation="CONCRETE"):
        ces = system.ces(sia=sia, progress=False, parallel=False)
    assert ces.sia is sia
    assert ces.config.formalism.iit.mip_search == "EXACT"
    assert ces.sia.config.formalism.iit.mip_search == "UPPER_BOUND"


@skip_if_no_emd_backend
def test_family_mismatch_is_a_user_error_even_without_snapshots(system):
    with IIT_3_CONFIG:
        three = system.ces()
    four = system.ces()
    for source, target in [(three, four), (four, three)]:
        with config.override(target.config):
            legacy = copy(source.sia)
            object.__setattr__(legacy, "config", None)
            with pytest.raises(ValueError, match=r"sia.*IIT_"):
                system.ces(sia=legacy)
            with pytest.raises(ValueError, match=r"distinctions.*IIT_"):
                system.ces(distinctions=source.distinctions)


@pytest.mark.parametrize("method", ["distinctions", "all_distinctions"])
def test_distinctions_honor_formalism(system, method):
    with IIT_4_CONFIG:
        expected = getattr(system, method)()
    assert getattr(system, method)(formalism="iit4_2023") == expected


def test_saved_result_interpretation_uses_recorded_precision(system):
    bundle = analyze(system.substrate, system.state, subset=system.unit_indices)
    sia = bundle.sia
    assert bool(sia)
    assert sia.integrated_fraction == pytest.approx(1)
    findings = sia.explain().findings
    with config.override(precision=1):
        assert bool(sia)
        assert sia.integrated_fraction == pytest.approx(1)
        assert sia.explain().findings == findings
        assert config.numerics.precision == 1


def test_analysis_exposes_its_snapshot_and_both_deltas(system):
    first = analyze(system.substrate, system.state, subset=system.unit_indices)
    second = analyze(system.substrate, system.state)
    assert first.config == first.ces.config == first.sia.config
    diff = first.diff(second)
    assert diff.delta_phi == pytest.approx(second.phi - first.phi)
    assert diff.delta_big_phi == pytest.approx(second.big_phi - first.big_phi)


@pytest.mark.parametrize("precision", [0, 13])
def test_comparison_of_saved_structures_uses_recorded_precision(system, precision):
    first = analyze(system.substrate, system.state, subset=system.unit_indices)
    with config.override(precision=precision):
        second = analyze(system.substrate, system.state)
    expected = first.diff(second).changes
    reverse = second.diff(first).changes
    assert any(item.kind == "relation_sum_phi" for item in expected)
    with config.override(precision=0):
        assert first.diff(second).changes == expected
        assert second.diff(first).changes == reverse
        assert config.numerics.precision == 0


def test_direct_congruence_uses_the_precision_of_the_saved_mechanisms():
    with config.override(**iit4_2026, parallel=False, progress_bars=False):
        system = System(Substrate([[0, 0], [1, 0], [1, 1], [0, 0]]), (0, 0))
        raw = system.all_distinctions()
        states = [tie.system_state for tie in system.sia().ties]
        expected = [raw.resolve_congruence(state) for state in states]
        assert any(d.effect_purview == (0, 1) for bag in expected for d in bag)
        data = serialize.dumps(raw)
        with config.override(precision=0):
            loaded = serialize.loads(data)
            actual = [loaded.resolve_congruence(state) for state in states]
            assert config.numerics.precision == 0
        assert actual == expected


@pytest.mark.parametrize("fmt", ["json", "msgpack"])
def test_resolved_distinctions_cannot_recover_dropped_mechanisms(fmt):
    # Tied system readings keep different sets of mechanisms. Filtering
    # the second collection again used to lose a mechanism from the first.
    substrate = Substrate(
        [
            [1, 0, 0.75],
            [1, 1, 0.5],
            [0.5, 0.25, 0.5],
            [0.75, 0.75, 0.25],
            [0.5, 1, 0.5],
            [0.75, 0.75, 1],
            [0, 0.75, 0.25],
            [0, 0.25, 0.75],
        ]
    )
    with config.override(**iit4_2026, parallel=False, progress_bars=False):
        system = System(substrate, (0, 0, 0))
        raw = system.all_distinctions()
        first, *peers = (system.ces(sia=tie) for tie in system.sia().ties)
        other = next(
            c
            for c in peers
            if c.distinctions.mechanisms != first.distinctions.mechanisms
        )
        assert first.big_phi != pytest.approx(other.big_phi)
        assert system.ces(sia=other.sia, distinctions=raw) == other
        loaded = serialize.loads(serialize.dumps(first, format=fmt), format=fmt)
        assert loaded.distinctions.config is loaded.config
        assert (
            loaded.distinctions.resolution_state == first.distinctions.resolution_state
        )
        assert system.ces(sia=first.sia, distinctions=loaded.distinctions) == first
        for bag in (first.distinctions, loaded.distinctions[:1]):
            saved = serialize.loads(serialize.dumps(bag, format=fmt), format=fmt)
            assert saved.config == bag.config
            with pytest.raises(ValueError, match="different specified system state"):
                system.ces(sia=other.sia, distinctions=saved)
            with pytest.raises(ValueError, match="all_distinctions"):
                saved.resolve_congruence(other.sia.system_state)


def test_compatible_mechanisms_can_be_reused_between_iit4_versions(system):
    with IIT_4_CONFIG:
        raw = system.all_distinctions()
    expected = system.ces()
    result = system.ces(distinctions=raw)
    assert result == expected
    assert result.distinctions.config == raw.config
    loaded = serialize.loads(serialize.dumps(result))
    assert loaded.distinctions.config == raw.config
    assert loaded.config == expected.config
    assert system.ces(distinctions=loaded.distinctions) == expected


@pytest.mark.parametrize("method", ["ANALYTICAL", "CONCRETE"])
def test_precomputed_relations_must_use_the_resolved_distinctions(system, method):
    build = FORMALISM_REGISTRY["IIT_4_0_2026"].build_ces
    with config.override(relation_computation=method):
        original = system.ces()
        restored = serialize.loads(serialize.dumps(original))
        reused = build(system, sia=original.sia, relations=restored.relations)
        assert reused.relations is restored.relations
        assert reused == original
        other = System(system.substrate, system.state).ces()
        with pytest.raises(ValueError, match=r"relations.*distinctions"):
            build(system, sia=original.sia, relations=other.relations)
        if method == "CONCRETE":
            subset = restored.relations.filter(lambda relation: len(relation) == 1)
            limited = build(system, sia=original.sia, relations=subset)
            assert limited.relations is subset
            assert serialize.loads(serialize.dumps(limited)) == limited
        else:
            fold = restored.fold([restored.distinctions[0]])
            with pytest.raises(ValueError, match=r"relations.*distinctions"):
                build(system, sia=original.sia, relations=fold.relations)


def test_iit4_versions_can_select_different_tied_states():
    substrate = Substrate(
        [
            [0, 0, 0],
            [0.75, 0, 1],
            [0.25, 0.5, 0.5],
            [0.75, 0.75, 0.5],
            [0.75, 0, 1],
            [0.25, 0.5, 1],
            [0, 0, 0],
            [0.75, 0, 0.75],
        ]
    )
    with config.override(**iit4_2026, parallel=False, progress_bars=False):
        system = System(substrate, (0, 0, 0))
        raw = system.all_distinctions()
        current = system.ces()
    with IIT_4_CONFIG:
        earlier = system.ces()
        assert (
            earlier.sia.system_state.cause.state != current.sia.system_state.cause.state
        )
        assert earlier.distinctions.mechanisms != current.distinctions.mechanisms
        assert system.ces(distinctions=raw) == earlier
        with pytest.raises(ValueError, match="different specified system state"):
            system.ces(distinctions=current.distinctions)


def test_relabel_keeps_the_source_settings_and_remaps_both_states(system):
    original = system.ces()
    with IIT_4_CONFIG:
        flipped = original.relabel({0: 1, 1: 0})
    assert flipped.provenance == original.provenance
    assert flipped.distinctions.config == original.config
    assert flipped.distinctions.resolution_state == tuple(
        sorted((1 - i, c, e) for i, c, e in original.distinctions.resolution_state)
    )
    assert flipped.relations.distinctions is flipped.distinctions


def test_manual_distinctions_have_no_snapshot_and_bad_types_fail_early(system):
    raw = system.all_distinctions()
    manual = UnresolvedDistinctions(tuple(raw))
    assert manual.config is None
    with pytest.raises(ValueError, match="unverified"):
        system.ces(distinctions=manual)
    with IIT_3_CONFIG, pytest.raises(ValueError, match="IIT_3_0"):
        system.ces(distinctions=manual)
    assert system.ces(distinctions=manual, allow_unverified=True) == system.ces()
    with pytest.raises(TypeError, match="distinctions"):
        system.ces(distinctions=iter(raw))
    with pytest.raises(TypeError, match="sia"):
        system.ces(sia=object())


def test_ties_and_complex_use_recorded_precision(system):
    sia = system.sia()
    complex_ = Complex(
        sia,
        system.substrate,
        unit_indices=system.unit_indices,
        excluded=(ExcludedCandidate((0,), sia.phi / 2),),
    )
    with config.override(precision=0):
        assert sia.tied_selections == ()
        assert not complex_.effectively_tied
        assert bool(complex_) == bool(sia) is True
        # Irreducibility is independent of the recorded and live precisions.
        assert replace(sia, config=None)


@skip_if_no_emd_backend
def test_candidate_filter_uses_selected_formalism_precision(system):
    with config.override(precision=0):
        results = system.substrate.irreducible_sias(
            system.state, candidates=[system], formalism="iit3", parallel=False
        )
    assert len(results) == 1 and results[0].config.numerics.precision == 6


def test_candidate_and_direct_iit3_calls_check_the_pin(system):
    pinned = replace(system, background_conditioning="CAUSAL_MARGINALIZATION")
    with IIT_3_CONFIG:
        for call in (
            iit3.sia,
            iit3.ces,
            FORMALISM_REGISTRY["IIT_3_0"].build_ces,
        ):
            with pytest.raises(ConfigurationError, match="background_conditioning"):
                call(pinned)
        with pytest.raises(ConfigurationError, match="background_conditioning"):
            system.substrate.all_sias(system.state, candidates=[pinned], parallel=False)


@pytest.mark.parametrize(
    "tpm,state,subsets,expected",
    [
        (
            [
                [0, 0, 0],
                [1, 1, 1],
                [1, 0, 0],
                [1, 0, 0],
                [1, 0, 0],
                [0, 0, 1],
                [1, 1, 1],
                [1, 1, 0],
            ],
            (1, 0, 0),
            [(0, 2), (1, 2)],
            [(0, 2)],
        ),
        (
            [
                [0, 1, 1],
                [1, 1, 1],
                [1, 1, 0],
                [0, 0, 1],
                [0, 1, 0],
                [1, 1, 0],
                [0, 1, 0],
                [1, 1, 0],
            ],
            (1, 1, 0),
            [(0, 1), (0, 2)],
            [],
        ),
    ],
)
def test_complex_ties_use_the_original_systems_and_their_sias(
    tpm, state, subsets, expected, monkeypatch
):
    substrate = Substrate(tpm)
    pin = "CONDITION_CURRENT_STATE"
    with IIT_4_CONFIG:
        candidates = [
            System(substrate, state, subset=units, background_conditioning=pin)
            for units in subsets
        ]
        first, second = (s.ces() for s in candidates)
        assert first.sia.phi == pytest.approx(second.sia.phi)
        if expected:
            assert first.big_phi > second.big_phi
        else:
            assert first.big_phi == pytest.approx(second.big_phi)
        calls = []
        original = System.ces

        def capture(self, **options):
            calls.append((self, options.get("sia")))
            return original(self, **options)

        monkeypatch.setattr(System, "ces", capture)
        found = substrate.complexes(
            state, candidates=iter([*candidates, subsets[0]]), parallel=False
        )
        assert [c.unit_indices for c in found] == expected
        assert len(calls) == len(candidates)
        for (system, sia), supplied in zip(calls, candidates, strict=True):
            assert system is supplied
            assert sia.config.formalism.iit.background_conditioning == pin


def test_direct_ces_rejects_incomplete_direction_search(system):
    with pytest.raises(ValueError, match=r"both.*cause.*effect"):
        iit4.ces(
            system,
            system_measure=resolve_system_measure(II),
            specification_measure=resolve_mechanism_measure(GID),
            sia_kwargs={"directions": [Direction.CAUSE]},
        )


@pytest.mark.parametrize(
    "directions", [[], ["cause"], [Direction.BIDIRECTIONAL], [Direction.CAUSE] * 2]
)
def test_invalid_directions_fail_even_for_empty_systems(system, directions):
    empty = System(system.substrate, system.state, subset=())
    for candidate in (system, empty):
        with pytest.raises(ValueError, match="direction"):
            candidate.sia(directions=iter(directions))


def test_cached_state_must_specify_the_right_units_and_directions(system):
    sia = system.sia()
    state = sia.system_state
    for bad_cause, problem in (
        (state.effect, "direction"),
        (replace(state.cause, purview=(1, 2)), "units"),
        (replace(state.cause, state=(5, 5)), "state"),
    ):
        bad = replace(state, cause=bad_cause)
        with pytest.raises(ValueError, match=problem):
            system.sia(system_state=bad)
        with pytest.raises(ValueError, match=problem):
            system.ces(sia=replace(sia, system_state=bad))
    with pytest.raises(ValueError, match="EFFECT"):
        system.sia(system_state=replace(state, effect=None))


def test_analysis_context_restores_on_early_failure_and_callback_mutation(system):
    before = config.snapshot()

    def compute(_system):
        config.precision = 3
        return config.numerics.precision

    assert analyze(system.substrate, system.state, compute=compute) == 3
    assert config.snapshot() == before
    with pytest.raises(ValueError, match="direction"):
        system.sia(system_measure=GID, directions=["invalid"])
    assert config.snapshot() == before
