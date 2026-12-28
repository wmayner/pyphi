"""End-to-end: disk hits equal recomputation; opt-in; bypasses."""

from __future__ import annotations

import struct

import pytest

from pyphi import System
from pyphi import examples
from pyphi.cache import disk
from pyphi.conf import config
from pyphi.conf import presets
from pyphi.warnings import PyPhiWarning


def _fresh_cache(tmp_path, monkeypatch):
    from pyphi import constants

    monkeypatch.setattr(constants, "DISK_CACHE_LOCATION", tmp_path)
    disk._RESULT_DISK_CACHE.hits = 0
    disk._RESULT_DISK_CACHE.misses = 0
    # Pin a clean-tree stamp so the key builds regardless of repo state.
    monkeypatch.setattr(disk, "_git_info", lambda: ("testsha", False))


def test_off_by_default_writes_nothing(tmp_path, monkeypatch):
    _fresh_cache(tmp_path, monkeypatch)
    with config.override(**presets.iit4_2023):
        examples.basic_system().sia()
    assert not any(tmp_path.rglob("*")), "cache off must create no files"


def test_sia_disk_hit_equals_recompute(tmp_path, monkeypatch):
    _fresh_cache(tmp_path, monkeypatch)
    with config.override(**presets.iit4_2023, disk_cache_results=True):
        cold = examples.basic_system().sia()
        warm = examples.basic_system().sia()  # second call: disk hit
    assert warm == cold
    assert disk._RESULT_DISK_CACHE.hits >= 1


def test_ces_disk_hit_equals_recompute(tmp_path, monkeypatch):
    _fresh_cache(tmp_path, monkeypatch)
    with config.override(**presets.iit4_2023, disk_cache_results=True):
        cold = examples.basic_system().ces()
        warm = examples.basic_system().ces()
    assert warm == cold


def test_a_damaged_file_is_not_used(tmp_path, monkeypatch):
    _fresh_cache(tmp_path, monkeypatch)
    with config.override(**presets.iit4_2023, disk_cache_results=True):
        system = examples.iit4_2023_fig1a_system()
        phi = system.sia().phi
        assert phi > 0
        (file,) = (tmp_path / "results").iterdir()
        data = file.read_bytes()
        encoded = struct.pack(">d", float(phi))
        position = data.find(encoded)
        assert position >= 0
        while position >= 0:
            damaged = bytearray(data)
            damaged[position + 2] ^= 1
            file.write_bytes(damaged)
            assert system.sia().phi == phi
            position = data.find(encoded, position + 1)
    assert disk._RESULT_DISK_CACHE.hits == 0


def test_xor_disk_hit_preserves_alternative_partition_groups(tmp_path, monkeypatch):
    _fresh_cache(tmp_path, monkeypatch)
    with config.override(**presets.iit4_2026, disk_cache_results=True):
        cold = examples.xor_system().ces()
        hits = disk._RESULT_DISK_CACHE.hits
        warm = examples.xor_system().ces()
        assert disk._RESULT_DISK_CACHE.hits > hits
    assert warm is not cold
    assert warm.provenance == cold.provenance
    for ces in (cold, warm):
        cause = ces[(0, 1)].cause
        other = next(t for t in cause.state_ties if t.specified_state.state == (1, 1, 1))
        assert other.num_purview_ties == 0
        assert other.purview_ties[0] is cause
        assert len(other.ria.partition_ties) == 2
        assert all(
            t.specified_state.state == (1, 1, 1) for t in other.ria.partition_ties
        )


def test_kwargs_bypass_the_cache(tmp_path, monkeypatch):
    _fresh_cache(tmp_path, monkeypatch)
    from pyphi.measures.distribution import resolve_system_measure

    with config.override(**presets.iit4_2023, disk_cache_results=True):
        # passing an explicit measure kwarg must bypass (key can't capture it)
        examples.basic_system().sia(
            system_measure=resolve_system_measure(
                config.formalism.iit.system_phi_measure
            )
        )
    assert not any(tmp_path.rglob("*")), "explicit kwargs must not be cached"


def test_config_flip_forces_recompute_not_stale_hit(tmp_path, monkeypatch):
    """A result-affecting config change must miss, not return the previous
    configuration's cached result."""
    _fresh_cache(tmp_path, monkeypatch)
    sub = examples.basic_substrate()
    state = examples.basic_state()
    with config.override(
        **presets.iit4_2023, relation_computation="CONCRETE", disk_cache_results=True
    ):
        first = sub.ces(state)
    with config.override(
        **presets.iit4_2023, relation_computation="ANALYTICAL", disk_cache_results=True
    ):
        second = sub.ces(state)
    assert type(first.relations).__name__ == "ConcreteRelations"
    assert type(second.relations).__name__ == "AnalyticalRelations"


def test_cache_write_failure_does_not_destroy_the_result(monkeypatch):
    """An OSError while persisting must not propagate: the freshly computed
    result (potentially hours of work) is returned; only the cache write is
    lost."""
    from pyphi.cache import disk as disk_module

    def failing_put(self, key, data):
        raise OSError("disk full")

    monkeypatch.setattr(disk_module.DiskCache, "put", failing_put)
    monkeypatch.setattr(disk_module.DiskCache, "get", lambda *_args: None)
    monkeypatch.setattr(disk_module, "result_cache_key", lambda *_a, **_k: "test-key")
    monkeypatch.setattr(disk_module.serialize, "dumps", lambda *_a, **_k: b"blob")
    with config.override(disk_cache_results=True):
        result = disk_module.maybe_disk_cached(
            system=None, kind="sia", compute=lambda: "computed", user_kwargs={}
        )
    assert result == "computed"


def test_sia_hit_carries_the_requesters_labels(tmp_path, monkeypatch):
    """The key is label-free by design, so a mathematically identical but
    differently-labeled system hits; the result must carry the requester's
    labels, not the computing system's."""
    from pyphi import System
    from pyphi.substrate import Substrate

    _fresh_cache(tmp_path, monkeypatch)
    with config.override(**presets.iit4_2023, disk_cache_results=True):
        cold = examples.basic_system().sia()
        sub = examples.basic_substrate()
        twin_sub = Substrate.from_factored(
            sub.factored_tpm, cm=sub.cm, unit_labels=("X", "Y", "Z")
        )
        warm = System(twin_sub, examples.basic_state()).sia()
    assert disk._RESULT_DISK_CACHE.hits >= 1
    assert warm.phi == cold.phi
    assert tuple(warm.unit_labels) == ("X", "Y", "Z")
    assert warm.cause is None or tuple(warm.cause.unit_labels) == ("X", "Y", "Z")


def test_ces_hit_carries_the_requesters_labels(tmp_path, monkeypatch):
    from pyphi import System
    from pyphi.substrate import Substrate

    _fresh_cache(tmp_path, monkeypatch)
    with config.override(**presets.iit4_2023, disk_cache_results=True):
        examples.basic_system().ces()
        sub = examples.basic_substrate()
        twin_sub = Substrate.from_factored(
            sub.factored_tpm, cm=sub.cm, unit_labels=("X", "Y", "Z")
        )
        warm = System(twin_sub, examples.basic_state()).ces()
    assert disk._RESULT_DISK_CACHE.hits >= 1
    d = next(iter(warm.distinctions))
    assert tuple(d.cause.unit_labels) == ("X", "Y", "Z")


def test_iit3_sia_hit_carries_the_requesters_labels(tmp_path, monkeypatch):
    from pyphi import System
    from pyphi.substrate import Substrate
    from test.conftest import IIT_3_CONFIG

    _fresh_cache(tmp_path, monkeypatch)
    with IIT_3_CONFIG, config.override(disk_cache_results=True):
        cold = examples.basic_system().sia()
        sub = examples.basic_substrate()
        twin_sub = Substrate.from_factored(
            sub.factored_tpm, cm=sub.cm, unit_labels=("X", "Y", "Z")
        )
        warm = System(twin_sub, examples.basic_state()).sia()
    assert disk._RESULT_DISK_CACHE.hits >= 1
    assert warm.phi == cold.phi
    assert tuple(warm.unit_labels) == ("X", "Y", "Z")


def test_serialization_failure_does_not_destroy_result(monkeypatch, tmp_path):
    """A cache-write failure of any kind is best-effort: the freshly computed
    result is still returned."""
    from pyphi.cache import disk

    def _fixed_key(*_args, **_kwargs):
        return "test-key"

    def _always_miss(_key):
        return None

    def _unserializable(*_args, **_kwargs):
        raise TypeError("unserializable")

    monkeypatch.setattr(disk, "result_cache_key", _fixed_key, raising=True)
    monkeypatch.setattr(disk._RESULT_DISK_CACHE, "get", _always_miss)
    monkeypatch.setattr(disk.serialize, "dumps", _unserializable)

    class _System:
        unit_labels = None

    result = disk.maybe_disk_cached(_System(), "sia", {}, lambda: "computed")
    assert result == "computed"


def test_supplied_system_state_bypasses_the_cache(tmp_path, monkeypatch):
    """A caller-supplied ``system_state`` must not read or write the plain
    ``sia()`` disk entry: nothing verifies it is the canonical state, so
    sharing the entry would let a non-canonical state poison (and be served
    by) the plain result.
    """
    _fresh_cache(tmp_path, monkeypatch)
    with config.override(**presets.iit4_2023):
        state = examples.basic_system().sia().system_state  # cache still off
    with config.override(**presets.iit4_2023, disk_cache_results=True):
        # Cold cache: a forced-state call must not populate the plain entry.
        examples.basic_system().sia(system_state=state)
    assert not any(tmp_path.rglob("*")), (
        "system_state calls must not write the disk cache"
    )


def test_progress_and_parallel_share_the_disk_entry(tmp_path, monkeypatch):
    _fresh_cache(tmp_path, monkeypatch)
    with config.override(**presets.iit4_2023, disk_cache_results=True):
        system = examples.basic_system()
        cold = system.sia(progress=False)
        warm = system.sia(parallel=False)
        assert warm == cold
        assert disk._RESULT_DISK_CACHE.hits == 1


def test_sia_uses_effective_partition_scheme_for_cache_and_snapshot(
    tmp_path, monkeypatch
):
    _fresh_cache(tmp_path, monkeypatch)
    scheme = "DIRECTED_BIPARTITION"
    with config.override(**presets.iit4_2026, disk_cache_results=True):
        system = examples.basic_system()
        cold = system.sia(partition_scheme=scheme)
        with config.override(system_partition_scheme=scheme):
            warm = system.sia()
            assert cold.config == warm.config == config.snapshot()
        assert warm == cold
        assert disk._RESULT_DISK_CACHE.hits == 1


def test_sia_warm_cache_still_rejects_invalid_options(tmp_path, monkeypatch):
    _fresh_cache(tmp_path, monkeypatch)
    with config.override(**presets.iit3, disk_cache_results=True):
        system = System(examples.basic_substrate(), examples.basic_state(), subset=())
        system.sia()
        system.sia()
        assert disk._RESULT_DISK_CACHE.hits == 1
        for option, value in [
            ("parallel", "False"),
            ("progress", "False"),
            ("partition_scheme", config.formalism.iit.system_partition_scheme),
        ]:
            with pytest.raises(TypeError, match=option):
                system.sia(**{option: value})
        assert disk._RESULT_DISK_CACHE.hits == 1


def test_custom_scheme_replacement_cannot_hit_stale_data(tmp_path, monkeypatch):
    from pyphi import partition
    from test.conftest import IIT_4_CONFIG

    _fresh_cache(tmp_path, monkeypatch)
    disk._warn_bypass.cache_clear()
    registry = partition.system_partition_types.store
    monkeypatch.setitem(registry, "W2A", partition.directed_set_partitions)

    def custom(nodes, unit_labels=None):
        yield list(partition.directed_set_partitions(nodes, unit_labels=unit_labels))[-1]

    with (
        IIT_4_CONFIG,
        config.override(disk_cache_results=True, system_partition_scheme="W2A"),
    ):
        system = examples.iit4_2023_fig1a_system()
        original = system.sia()
        monkeypatch.setitem(registry, "W2A", custom)
        with pytest.warns(PyPhiWarning, match="__pyphi_cache_id__"):
            assert disk.result_cache_key(system, "sia", config.snapshot()) is None
        replacement = system.sia()
        assert replacement.phi != original.phi
        with config.override(disk_cache_results=False):
            assert system.sia() == replacement
        monkeypatch.setattr(
            custom, "__pyphi_cache_id__", "test:custom:v1", raising=False
        )
        first = disk.result_cache_key(system, "sia", config.snapshot())
        monkeypatch.setattr(custom, "__pyphi_cache_id__", "test:custom:v2")
        second = disk.result_cache_key(system, "sia", config.snapshot())
        assert first and second and first != second
        assert disk._RESULT_DISK_CACHE.get(second) is None


def test_a_warning_says_once_why_the_cache_is_not_used(tmp_path, monkeypatch):
    _fresh_cache(tmp_path, monkeypatch)
    disk._warn_bypass.cache_clear()
    monkeypatch.setattr(disk, "_git_info", lambda: ("head", True))
    with (
        config.override(**presets.iit4_2023, disk_cache_results=True),
        pytest.warns(PyPhiWarning, match="changed since the last commit") as warned,
    ):
        for _ in range(2):
            examples.basic_system().sia()
    (warning,) = warned
    assert warning.filename == __file__
