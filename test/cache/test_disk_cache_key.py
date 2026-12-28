"""Cache-key builder: separates what changes a result, reuses what doesn't."""

from __future__ import annotations

import functools
import importlib

import pytest

from pyphi import examples
from pyphi.cache import disk
from pyphi.conf import config
from pyphi.conf import presets
from pyphi.conf.registered import REGISTRIES
from pyphi.conf.registered import load_registry
from pyphi.measures.distribution import emd
from pyphi.parallel import map_reduce
from pyphi.substrate import Substrate


@pytest.fixture(autouse=True)
def _clean_tree(monkeypatch):
    """Force a clean-tree git stamp so keys are built regardless of repo state.

    The real working tree is dirty during development, which would make every
    key ``None``; pin a deterministic clean stamp here. The dirty-tree test
    overrides this.
    """
    monkeypatch.setattr(disk, "_git_info", lambda: ("testsha", False))


def test_key_is_hex_str_and_deterministic():
    with config.override(**presets.iit4_2023):
        s = examples.basic_system()
        k1 = disk.result_cache_key(s, "sia", config.snapshot())
        k2 = disk.result_cache_key(s, "sia", config.snapshot())
        assert isinstance(k1, str) and k1 == k2
        int(k1, 16)  # hex


def test_kind_separates_sia_from_ces():
    with config.override(**presets.iit4_2023):
        s = examples.basic_system()
        k_sia = disk.result_cache_key(s, "sia", config.snapshot())
        k_ces = disk.result_cache_key(s, "ces", config.snapshot())
        assert k_sia != k_ces


def test_format_change_invalidates_entries_with_incomplete_ties(monkeypatch):
    from pyphi import serialize

    s = examples.basic_system()
    before = disk.result_cache_key(s, "ces", config.snapshot())
    monkeypatch.setattr(serialize, "FORMAT_VERSION", serialize.FORMAT_VERSION + 1)
    assert before != disk.result_cache_key(s, "ces", config.snapshot())


def test_config_separates_formalism_versions():
    s = examples.basic_system()
    with config.override(**presets.iit4_2023):
        snap_2023 = config.snapshot()
    with config.override(**presets.iit4_2026):
        snap_2026 = config.snapshot()
    k_2023 = disk.result_cache_key(s, "sia", snap_2023)
    k_2026 = disk.result_cache_key(s, "sia", snap_2026)
    assert k_2023 != k_2026


def test_relabeled_equivalent_system_shares_key():
    from pyphi import System

    with config.override(**presets.iit4_2023):
        s = examples.basic_system()
        relabeled = Substrate(
            s.substrate.tpm,
            cm=s.substrate.cm,
            unit_labels=("X", "Y", "Z"),
        )
        s2 = System(relabeled, s.state)
        k1 = disk.result_cache_key(s, "sia", config.snapshot())
        k2 = disk.result_cache_key(s2, "sia", config.snapshot())
        assert k1 == k2


def test_dirty_tree_returns_none(monkeypatch):
    monkeypatch.setattr(disk, "_git_info", lambda: ("abc123", True))
    with config.override(**presets.iit4_2023):
        s = examples.basic_system()
        assert disk.result_cache_key(s, "sia", config.snapshot()) is None


def test_other_code_of_pyphi_has_other_keys(monkeypatch):
    """A commit identifies the code or, if PyPhi is not in a repository, its version."""
    system, keys = examples.basic_system(), set()
    for commit, version in (("a", "2.0"), ("b", "2.0"), (None, "2.0"), (None, "2.1")):
        monkeypatch.setattr(disk, "_git_info", lambda sha=commit: (sha, False))
        monkeypatch.setattr(disk, "_pyphi_version", lambda version=version: version)
        keys.add(disk.result_cache_key(system, "sia", config.snapshot()))
    assert len(keys) == 4


def test_config_digest_covers_every_formalism_and_numerics_field():
    """Complete by construction: no result-affecting config field may be
    missing from the key digest (an omitted field means a config change can
    silently return the previous configuration's cached result)."""
    import dataclasses

    from pyphi.conf.formalism import ActualCausationConfig
    from pyphi.conf.formalism import IITConfig
    from pyphi.conf.numerics import NumericsConfig

    digest = disk._config_digest(config.snapshot()).decode()
    for cls in (IITConfig, ActualCausationConfig, NumericsConfig):
        for f in dataclasses.fields(cls):
            assert f.name in digest, f"digest omits {cls.__name__}.{f.name}"


@pytest.mark.parametrize(
    ("field", "alternate"),
    [
        ("system_partition_include_total", True),
        ("relation_computation", "CONCRETE"),
        ("assume_partitions_cannot_create_new_concepts", True),
        ("shortcircuit_sia", False),
        ("shortcircuit_distinctions", False),
        ("single_micro_units_with_selfloops_have_phi", False),
        ("precision", 6),
    ],
)
def test_config_separates_result_affecting_fields(field, alternate):
    with config.override(**presets.iit4_2023):
        s = examples.basic_system()
        base = disk.result_cache_key(s, "ces", config.snapshot())
    with config.override(presets.iit4_2023, **{field: alternate}):
        changed = disk.result_cache_key(s, "ces", config.snapshot())
    assert base != changed, f"key ignores result-affecting field {field!r}"


def _new_function():
    return lambda *_: 0.0


def _wrapper_of_a_pyphi_function():
    return functools.wraps(emd)(lambda *args: 2 * emd(*args))


def _partial_pyphi_function():
    return functools.partial(emd, direction=None)


@pytest.mark.parametrize(
    "make", [_new_function, _wrapper_of_a_pyphi_function, _partial_pyphi_function]
)
@pytest.mark.parametrize("option", REGISTRIES["iit"])
def test_a_users_function_needs_an_id_that_is_part_of_the_key(option, make, monkeypatch):
    module, attribute = REGISTRIES["iit"][option][0]
    registry = getattr(importlib.import_module(module), attribute)
    function = make()
    monkeypatch.setitem(registry.store, "MINE", function)
    system = examples.basic_system()
    with config.override(
        {f"iit.{option}": "MINE", "infrastructure.validate_config": False}
    ):
        assert disk.result_cache_key(system, "sia", config.snapshot()) is None
        keys = set()
        for version in ("v1", "v2"):
            function.__pyphi_cache_id__ = version
            keys.add(disk.result_cache_key(system, "sia", config.snapshot()))
    assert len(keys) == 2
    assert None not in keys


def test_the_partition_measure_of_a_measure_needs_an_id(monkeypatch):
    from pyphi.measures.distribution import composite_measures

    def measure(*args):
        return 0.0

    measure.__pyphi_cache_id__ = "v1"
    measure.partition_measure = lambda *_: 0.0
    monkeypatch.setitem(composite_measures.store, "MINE", measure)
    system = examples.basic_system()
    with config.override(system_phi_measure="MINE", validate_config=False):
        assert disk.result_cache_key(system, "sia", config.snapshot()) is None


def test_every_registered_function_of_pyphi_has_an_identity():
    system = examples.basic_system()
    for option, registries in REGISTRIES["iit"].items():
        for module, attribute in registries:
            for name in getattr(importlib.import_module(module), attribute):
                with config.override({f"iit.{option}": name}, validate_config=False):
                    key = disk.result_cache_key(system, "sia", config.snapshot())
                assert key is not None, (option, name)


def test_the_functions_of_pyphi_have_the_same_identity_in_a_worker():
    """Otherwise a parallel sweep doesn't use the results on disk."""
    registries = {
        path
        for options in REGISTRIES.values()
        for paths in options.values()
        for path in paths
    }
    entries = [
        entry for path in registries for entry in load_registry(*path).store.values()
    ]
    with config.override(parallel_workers=2):
        identities = map_reduce(
            disk._identity, entries, parallel=True, sequential_threshold=1
        )
    assert identities == [disk._identity(entry) for entry in entries]
