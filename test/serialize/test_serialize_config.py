"""Round-tripping of the config snapshot attached to result objects."""

import functools
import gc
import json
from dataclasses import fields
from pathlib import Path

import msgspec
import numpy as np
import pytest

import pyphi
from pyphi import actual
from pyphi import examples
from pyphi import serialize
from pyphi.actual import Transition
from pyphi.conf import presets
from pyphi.conf.formalism import REMOVED_ACTUAL_CAUSATION_FIELDS
from pyphi.conf.snapshot import ConfigSnapshot
from pyphi.direction import Direction
from pyphi.estimate import estimate_substrate
from pyphi.estimate import phi_posterior
from pyphi.formalism.iit4 import NullSystemIrreducibilityAnalysis
from pyphi.formalism.iit4 import SystemIrreducibilityAnalysis
from pyphi.landscape import landscape_section
from pyphi.landscape import perturb
from pyphi.landscape import weight_axis
from pyphi.models.complex import Complex
from pyphi.models.diff import ResultDiff
from pyphi.models.partitions import DirectedBipartition
from pyphi.models.partitions import NullCut
from pyphi.models.sia import IIT3SystemIrreducibilityAnalysis
from pyphi.optimization import optimize
from pyphi.optimization import weight_axes
from pyphi.substrate_generator import ising
from pyphi.sweeps import sweep
from test.conftest import IIT_3_CONFIG
from test.conftest import skip_if_no_emd_backend

FORMATS = ["json", "msgpack"]

PRESET_NAMES = ["iit3", "iit4_2023", "iit4_2026"]


def round_trip(obj, fmt="msgpack"):
    return serialize.loads(serialize.dumps(obj, format=fmt), format=fmt)


def make_sia():
    return SystemIrreducibilityAnalysis(phi=0.5, partition=NullCut((0, 1)))


def assert_snapshots_equal_field_for_field(a: ConfigSnapshot, b: ConfigSnapshot):
    for layer_name in ("infrastructure", "numerics"):
        a_layer = getattr(a, layer_name)
        b_layer = getattr(b, layer_name)
        for f in fields(a_layer):
            a_val = getattr(a_layer, f.name)
            b_val = getattr(b_layer, f.name)
            assert a_val == b_val, f"{layer_name}.{f.name}: {a_val!r} != {b_val!r}"
            assert type(a_val) is type(b_val), f"{layer_name}.{f.name} type"
    for sub_name in ("iit", "actual_causation"):
        a_sub = getattr(a.formalism, sub_name)
        b_sub = getattr(b.formalism, sub_name)
        for f in fields(a_sub):
            a_val = getattr(a_sub, f.name)
            b_val = getattr(b_sub, f.name)
            assert a_val == b_val, (
                f"formalism.{sub_name}.{f.name}: {a_val!r} != {b_val!r}"
            )
            assert type(a_val) is type(b_val), f"formalism.{sub_name}.{f.name} type"


@pytest.mark.parametrize("fmt", FORMATS)
@pytest.mark.parametrize("preset_name", PRESET_NAMES)
def test_config_snapshot_round_trips_every_preset(preset_name, fmt):
    with pyphi.config.override(**getattr(presets, preset_name)):
        obj = make_sia()
    assert isinstance(obj.config, ConfigSnapshot)
    restored = round_trip(obj, fmt)
    assert isinstance(restored.config, ConfigSnapshot)
    assert_snapshots_equal_field_for_field(obj.config, restored.config)
    assert restored.config == obj.config


def test_loaded_result_diff_returns_result_diff():
    with pyphi.config.override(**presets.iit4_2023):
        sia = examples.basic_system().sia()
    loaded = round_trip(sia)
    assert isinstance(sia.diff(loaded), ResultDiff)
    assert isinstance(loaded.diff(sia), ResultDiff)
    assert isinstance(loaded.diff(loaded), ResultDiff)


def test_rerun_recipe_works_on_loaded_result():
    with pyphi.config.override(**presets.iit4_2023):
        obj = make_sia()
    loaded = round_trip(obj)
    with pyphi.config.override(**loaded.config.as_overrides()):
        assert pyphi.config.formalism.iit.version == "IIT_4_0_2023"


def test_loaded_iit3_analysis_keeps_big_phi_label():
    # An IIT 3.0 result's Φ label must come from its own stored config,
    # not from the ambient default at load time.
    with pyphi.config.override(**presets.iit3):
        ana = pyphi.analyze(examples.basic_substrate(), (1, 0, 0))
    assert ana._phi_label == "Φ"
    # Load under the ambient (IIT 4.0) default.
    loaded = round_trip(ana)
    assert loaded._phi_label == "Φ"
    assert "Φ" in loaded._describe(0).compact


def test_legacy_frozenmap_repr_config_loads():
    # Payloads written by earlier 2.0 builds stored the parallel-evaluation
    # mappings as FrozenMap repr strings; they must still rehydrate.
    obj = make_sia()
    data = json.loads(serialize.dumps(obj, format="json"))
    infra = data["payload"]["config"]["infrastructure"]
    mangled = [k for k, v in infra.items() if isinstance(v, dict)]
    assert mangled, "expected mapping-valued infrastructure fields"
    for key in mangled:
        infra[key] = f"FrozenMap({infra[key]!r})"
    restored = serialize.loads(json.dumps(data).encode(), format="json")
    assert isinstance(restored.config, ConfigSnapshot)
    assert_snapshots_equal_field_for_field(obj.config, restored.config)


def test_config_from_unknown_fields_is_ignored():
    # Fields written by other PyPhi versions don't break rehydration.
    obj = make_sia()
    data = json.loads(serialize.dumps(obj, format="json"))
    data["payload"]["config"]["numerics"]["not_a_real_field"] = 42
    data["payload"]["config"]["formalism"]["iit"]["not_a_real_field"] = "x"
    restored = serialize.loads(json.dumps(data).encode(), format="json")
    assert isinstance(restored.config, ConfigSnapshot)
    assert restored.config == obj.config


# ---- every result type that stores a config loads it as a snapshot ----

FIG1A_WEIGHTS = np.array(
    [
        [-0.2, 0.7, 0.2],
        [0.7, -0.2, 0.0],
        [0.0, -0.8, 0.2],
    ]
)

# name -> (builder, accessor returning every config the object holds, the
# formalism version the object is built under). Every carrier is built under a
# formalism other than the ambient default, so a loader that substituted the
# ambient configuration for the stored one would fail the comparison.
CARRIERS = {}


def carrier(version, configs=lambda obj: [obj.config]):
    def register(build):
        CARRIERS[build.__name__] = (functools.cache(build), configs, version)
        return build

    return register


@pytest.fixture(scope="module", autouse=True)
def _release_carriers():
    """Drop the built results when this module finishes.

    While an ``Analysis`` is alive, a later analysis of an equal substrate
    makes a different number of ``FrozenMap`` calls, which are among the call
    counts that ``test/integration/test_perf_counters.py`` pins. Holding the
    results for the whole session would make that test depend on whether this
    module ran before it.
    """
    yield
    for build, _, _ in CARRIERS.values():
        build.cache_clear()
    gc.collect()


def _iit4_2023():
    return pyphi.config.override(**presets.iit4_2023, progress_bars=False)


@carrier("IIT_4_0_2023")
def iit4_sia():
    with _iit4_2023():
        return examples.basic_system().sia()


@carrier("IIT_4_0_2023")
def iit4_null_sia():
    with _iit4_2023():
        return NullSystemIrreducibilityAnalysis(node_indices=(0, 1))


@carrier("IIT_4_0_2023")
def cause_effect_structure():
    with _iit4_2023():
        return examples.basic_substrate().ces((1, 0, 0))


@carrier("IIT_4_0_2023", lambda a: [a.sia.config, a.ces.config])
def analysis():
    with _iit4_2023():
        return pyphi.analyze(
            examples.basic_substrate(), (1, 0, 0), parallel=False, progress=False
        )


@carrier("IIT_4_0_2023", lambda c: [c.sia.config])
def complex_():
    with _iit4_2023():
        return Complex(
            sia=NullSystemIrreducibilityAnalysis(node_indices=(0, 1)),
            substrate=examples.basic_substrate(),
            is_maximal=True,
        )


@carrier("IIT_3_0")
def iit3_sia():
    with IIT_3_CONFIG:
        return IIT3SystemIrreducibilityAnalysis(
            phi=0.5,
            partition=DirectedBipartition(Direction.CAUSE, (0,), (1,)),
            node_indices=(0, 1),
            current_state=(1, 0),
        )


@carrier("IIT_3_0", lambda a: [a.sia.config, a.ces.config])
def iit3_analysis():
    with IIT_3_CONFIG:
        return pyphi.analyze(
            examples.basic_substrate(), (1, 0, 0), parallel=False, progress=False
        )


def _transition():
    return Transition(
        examples.actual_causation_substrate(),
        before_state=(1, 1),
        after_state=(1, 1),
        cause_indices=(0, 1),
        effect_indices=(0, 1),
    )


@carrier("IIT_4_0_2023")
def actual_causation_sia():
    with _iit4_2023():
        return actual.sia(_transition())


@carrier("IIT_4_0_2023")
def actual_causation_null_sia():
    with _iit4_2023():
        return actual._null_ac_sia(_transition(), Direction.CAUSE)


@carrier("IIT_4_0_2023")
def phi_posterior_():
    trajectory = np.array([[0, 0, 0], [1, 0, 0], [0, 0, 0], [1, 0, 0]] * 5)
    with _iit4_2023():
        posterior = estimate_substrate(trajectory, regime="observational")
        return phi_posterior(posterior, (1, 0, 0), n_samples=4, seed=3)


@carrier("IIT_4_0_2023", lambda s: [r.config for r in s.results])
def sweep_result():
    with _iit4_2023():
        return sweep(examples.basic_substrate(), states="all", parallel=False)


def _weight_axis():
    return weight_axis([ising.probability] * 3, FIG1A_WEIGHTS, (0, 1), temperature=0.25)


@carrier("IIT_4_0_2023", lambda s: [sia.config for sia in s.sias])
def landscape_section_():
    with _iit4_2023():
        return landscape_section(_weight_axis(), (1, 0, 0), [0.6, 0.7])


@carrier("IIT_4_0_2023", lambda p: [sia.config for sia in p.sias])
def perturbation():
    with _iit4_2023():
        return perturb(_weight_axis(), (1, 0, 0), 0.6)


@carrier("IIT_4_0_2023", lambda r: [r.best_sia.config])
def optimization_result():
    axes = weight_axes(
        [ising.probability] * 3, FIG1A_WEIGHTS, [(0, 1)], temperature=0.25
    )
    with _iit4_2023():
        return optimize(
            axes,
            (1, 0, 0),
            [(0.2, 1.2)],
            seed=5,
            popsize=4,
            maxiter=3,
            parallel=False,
        )


def _carrier_params():
    return [
        pytest.param(
            name,
            marks=[skip_if_no_emd_backend] if name == "iit3_analysis" else [],
            id=name,
        )
        for name in CARRIERS
    ]


@pytest.mark.parametrize("fmt", FORMATS)
@pytest.mark.parametrize("name", _carrier_params())
def test_every_config_carrier_loads_a_config_snapshot(name, fmt):
    if name in {"sweep_result", "landscape_section_", "optimization_result"}:
        pytest.importorskip("pyarrow")
    build, configs, version = CARRIERS[name]
    obj = build()
    originals = configs(obj)
    assert originals, "the carrier holds no config to check"
    # Deserialize under a different preset to catch reads of the ambient config.
    with pyphi.config.override(**presets.iit4_2026):
        assert pyphi.config.formalism.iit.version != version
        loaded = configs(round_trip(obj, fmt))
    assert len(loaded) == len(originals)
    for before, after in zip(originals, loaded, strict=True):
        assert isinstance(before, ConfigSnapshot)
        # A snapshot, not the plain mapping it is stored as.
        assert isinstance(after, ConfigSnapshot)
        assert after.formalism.iit.version == version
        assert after.numerics.precision == before.numerics.precision
        assert after == before
        assert_snapshots_equal_field_for_field(before, after)
        assert after.as_overrides() == before.as_overrides()


@pytest.mark.parametrize("fmt", FORMATS)
def test_optimization_settings_snapshot_round_trips(fmt):
    pytest.importorskip("pyarrow")
    # ``config_snapshot`` on an optimization result is by design a plain
    # mapping of the three settings the search fixed, not a ``ConfigSnapshot``;
    # the full snapshot is on ``best_sia``.
    result = CARRIERS["optimization_result"][0]()
    restored = round_trip(result, fmt)
    assert restored.config_snapshot == result.config_snapshot
    assert restored.config_snapshot == {
        "precision": result.best_sia.config.numerics.precision,
        "formalism": "IIT_4_0_2023",
        "shortcircuit_sia": False,
    }


# ---- options the configuration no longer has ----


def _with_actual_causation_options(obj, fmt, options):
    """``obj`` serialized, with ``options`` added to every stored config's
    ``formalism.actual_causation`` section."""
    codec = msgspec.json if fmt == "json" else msgspec.msgpack
    doc = codec.decode(serialize.dumps(obj, format=fmt))
    edited = 0

    def visit(node):
        nonlocal edited
        if isinstance(node, dict):
            formalism = node.get("formalism")
            if isinstance(formalism, dict) and "actual_causation" in formalism:
                formalism["actual_causation"].update(options)
                edited += 1
            for value in node.values():
                visit(value)
        elif isinstance(node, list):
            for value in node:
                visit(value)

    visit(doc)
    assert edited, "the document stores no config"
    return codec.encode(doc)


@pytest.mark.parametrize("fmt", FORMATS)
@pytest.mark.parametrize(
    "options",
    [
        # The values every file written with the two options carries.
        {"background_scheme": "UNIFORM", "alpha_aggregation": "SUBTRACTIVE"},
        # Neither option is read, whatever it holds.
        {"background_scheme": "NOT_A_SCHEME", "alpha_aggregation": 3},
        {"background_scheme": "UNIFORM"},
        {"alpha_aggregation": "SUBTRACTIVE"},
    ],
    ids=["historical", "unregistered", "background-only", "aggregation-only"],
)
@pytest.mark.parametrize("name", ["iit4_sia", "actual_causation_sia", "analysis"])
def test_removed_actual_causation_options_are_dropped_on_load(name, options, fmt):
    assert set(options) <= REMOVED_ACTUAL_CAUSATION_FIELDS
    build, configs, _ = CARRIERS[name]
    obj = build()
    data = _with_actual_causation_options(obj, fmt, options)
    restored = serialize.loads(data, format=fmt)
    for before, after in zip(configs(obj), configs(restored), strict=True):
        assert isinstance(after, ConfigSnapshot)
        assert after == before
        assert_snapshots_equal_field_for_field(before, after)
    assert restored == obj


def test_removed_options_do_not_displace_the_options_beside_them():
    with pyphi.config.override(**presets.iit4_2023):
        obj = make_sia()
    data = json.loads(serialize.dumps(obj, format="json"))
    section = data["payload"]["config"]["formalism"]["actual_causation"]
    section["background_scheme"] = "UNIFORM"
    section["alpha_aggregation"] = "SUBTRACTIVE"
    # An option that still exists, at a value other than its default.
    assert section["mechanism_partition_scheme"] == "JOINT_PARTITION_ALL"
    section["mechanism_partition_scheme"] = "JOINT_BIPARTITION"
    restored = serialize.loads(json.dumps(data).encode(), format="json")
    actual_causation = restored.config.formalism.actual_causation
    assert actual_causation.mechanism_partition_scheme == "JOINT_BIPARTITION"
    assert restored.config.formalism.iit.version == "IIT_4_0_2023"


def test_saved_file_with_removed_options_loads():
    path = Path(__file__).parent.parent / "data/serialize/rc3_fig1a_ab_analysis.json"
    stored = json.loads(path.read_bytes())["payload"]["sia"]["config"]
    assert set(stored["formalism"]["actual_causation"]) >= (
        REMOVED_ACTUAL_CAUSATION_FIELDS
    )
    loaded = serialize.load(path)
    for snapshot in (loaded.sia.config, loaded.ces.config):
        assert isinstance(snapshot, ConfigSnapshot)
        assert snapshot.formalism.iit.version == stored["formalism"]["iit"]["version"]
        assert snapshot.numerics.precision == stored["numerics"]["precision"]
