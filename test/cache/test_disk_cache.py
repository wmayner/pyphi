"""Disk-backed result store: round-trip, atomic writes, corruption tolerance."""

from __future__ import annotations

import subprocess
import sys

from pyphi.cache import disk
from pyphi.cache.disk import DiskCache
from pyphi.cache.disk import _decode_or_none


def test_put_get_round_trip(tmp_path, monkeypatch):
    from pyphi import constants

    monkeypatch.setattr(constants, "DISK_CACHE_LOCATION", tmp_path)
    cache = DiskCache("test.disk", "results_t1")
    assert cache.get("abc") is None  # miss before put
    cache.put("abc", b"hello")
    assert cache.get("abc") == b"hello"
    assert cache.cache_info() == (1, 1, None, 1)
    cache.cache_clear()
    assert cache.get("abc") is None
    assert cache.cache_info().currsize == 0


def test_decode_or_none_tolerates_corruption():
    assert _decode_or_none(b"not a valid record") is None


def test_puts_use_distinct_temp_files(tmp_path, monkeypatch):
    """Guards defect: the temp name was keyed on pid alone, so two threads
    writing the same key collided on the temp path and one raised
    ``FileNotFoundError``."""
    from pathlib import Path

    from pyphi import constants

    monkeypatch.setattr(constants, "DISK_CACHE_LOCATION", tmp_path)
    cache = DiskCache("test.disk", "results_tmpname")
    recorded = []
    original = Path.write_bytes

    def recording(self, data):
        recorded.append(str(self))
        return original(self, data)

    monkeypatch.setattr(Path, "write_bytes", recording)
    cache.put("k", b"one")
    cache.put("k", b"two")
    assert len(recorded) == 2
    assert recorded[0] != recorded[1]
    assert cache.get("k") == b"two"


def test_clear_all_keeps_the_results_on_disk(tmp_path, monkeypatch):
    """It is there to free memory. Only :func:`pyphi.cache.clear` deletes the files."""
    import pyphi
    from pyphi import constants

    monkeypatch.setattr(constants, "DISK_CACHE_LOCATION", tmp_path)
    disk._RESULT_DISK_CACHE.put("abc", b"result")
    pyphi.cache.clear_all()
    assert disk._RESULT_DISK_CACHE.get("abc") == b"result"
    pyphi.cache.clear("disk.results")
    assert disk._RESULT_DISK_CACHE.get("abc") is None


def test_results_on_disk_can_be_deleted_in_a_new_session(tmp_path, monkeypatch):
    """No analysis has loaded the module of the disk cache there."""
    monkeypatch.chdir(tmp_path)
    disk._RESULT_DISK_CACHE.put("abc", b"result")
    code = "import pyphi; pyphi.cache.clear('disk.results')"
    subprocess.run([sys.executable, "-c", code], check=True, capture_output=True)
    assert disk._RESULT_DISK_CACHE.get("abc") is None
