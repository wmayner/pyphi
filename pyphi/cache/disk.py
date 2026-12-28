"""The cache of complete results on disk.

If ``pyphi.config.disk_cache_results`` is ``True``, each system irreducibility
analysis and cause-effect structure is saved in ``__pyphi_cache__/results`` in
the working directory. When the same one is requested again, also by another
process, it is loaded from there.

The name of a file is a checksum of everything that the result depends on: the
system, the options in ``formalism`` and ``numerics``, the version of PyPhi and
the format of the file. In some cases there is no such checksum, and the result
is computed without the cache. A :class:`~pyphi.warnings.PyPhiWarning` then says
why:

- PyPhi runs from its repository, and its code has uncommitted changes.
- The settings name a function or object that is not part of PyPhi, such as a
  measure, a partition scheme, a rule for ties or a version of IIT that you
  registered. Give it a ``__pyphi_cache_id__``, a string that must change
  whenever the function does, so that its results can be cached.
- The analysis is called with arguments other than ``partition_scheme``,
  ``parallel`` and ``progress``.

A file that cannot be read or is damaged is ignored, and its result is computed
again.
"""

from __future__ import annotations

import dataclasses
import hashlib
import os
import threading
import uuid
import warnings
from functools import lru_cache
from pathlib import Path
from typing import Any

from pyphi import constants
from pyphi.cache.cache_utils import _CacheInfo
from pyphi.cache.registry import register as _register_policy
from pyphi.conf.registered import is_part_of_pyphi
from pyphi.conf.registered import registered_entries
from pyphi.provenance import _PACKAGE_ROOT
from pyphi.provenance import _git_info
from pyphi.provenance import _pyphi_version
from pyphi.warnings import PyPhiWarning


def __getattr__(name: str) -> Any:
    """Import :mod:`pyphi.serialize` when it is first needed."""
    if name == "serialize":
        from pyphi import serialize as _serialize

        globals()["serialize"] = _serialize
        return _serialize
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


def _get_serialize() -> Any:
    """Return :mod:`pyphi.serialize`, or what a test has put in its place."""
    mod = globals().get("serialize")
    return mod if mod is not None else __getattr__("serialize")


def _decode_or_none(data: bytes, unit_labels: Any = None) -> Any | None:
    """Return the result in ``data``, or ``None`` if it cannot be read.

    ``unit_labels`` replaces the labels that were saved, because an equal system
    with other labels can have saved the result.
    """
    try:
        return _get_serialize().loads(data, format="msgpack", unit_labels=unit_labels)
    except Exception:
        _warn_bypass("a saved result cannot be read")
        return None


@lru_cache(maxsize=64)
def _warn_bypass(reason: str) -> None:
    """Warn that the disk cache is not used, once for each reason."""
    warnings.warn(
        f"The disk cache is not used for a result, because {reason}.",
        PyPhiWarning,
        skip_file_prefixes=(f"{_PACKAGE_ROOT}{os.sep}",),
    )


_CHECKSUM_SIZE = 16


def _checksum(data: bytes) -> bytes:
    return hashlib.blake2b(data, digest_size=_CHECKSUM_SIZE).digest()


class DiskCache:
    """A cache that keeps each entry in a file, with a checksum to notice damage.

    :func:`pyphi.cache.clear_all` does not empty it. To delete the files, use
    :meth:`clear` or ``pyphi.cache.clear(name)``.

    Parameters
    ----------
    name : str
        The name under which :func:`pyphi.cache.info` lists the cache.
    subdir : str
        The folder for the files, inside ``__pyphi_cache__`` in the working
        directory.

    Attributes
    ----------
    hits : int
        How often this process found an entry.
    misses : int
        How often it did not.
    """

    persistent = True

    def __init__(self, name: str, subdir: str) -> None:
        self.name = name
        self._subdir = subdir
        self.hits = 0
        self.misses = 0
        self._lock = threading.Lock()
        _register_policy(self)

    @property
    def _dir(self) -> Path:
        return constants.DISK_CACHE_LOCATION / self._subdir

    def get(self, key: str) -> bytes | None:
        """Return an entry, or ``None`` if there is none or its file is damaged."""
        data = self._read(key)
        with self._lock:
            if data is None:
                self.misses += 1
            else:
                self.hits += 1
        return data

    def _read(self, key: str) -> bytes | None:
        try:
            content = (self._dir / key).read_bytes()
        except FileNotFoundError:
            return None
        except OSError as exc:
            _warn_bypass(f"a file cannot be read: {exc.strerror}")
            return None
        checksum, data = content[:_CHECKSUM_SIZE], content[_CHECKSUM_SIZE:]
        if checksum != _checksum(data):
            _warn_bypass("a file is damaged")
            return None
        return data

    def put(self, key: str, data: bytes) -> None:
        """Write an entry. Other processes see the complete file or no file."""
        self._dir.mkdir(parents=True, exist_ok=True)
        # The temp name is unique per call, not just per process: two threads
        # writing the same key must not collide on the temp path.
        tmp = self._dir / f".{key}.{os.getpid()}.{uuid.uuid4().hex}.tmp"
        try:
            tmp.write_bytes(_checksum(data) + data)
            tmp.replace(self._dir / key)
        finally:
            tmp.unlink(missing_ok=True)

    def clear(self) -> None:
        """Delete every file of the cache."""
        if self._dir.exists():
            for path in self._dir.iterdir():
                if path.is_file():
                    path.unlink()

    @property
    def size(self) -> int:
        """The number of files."""
        if not self._dir.exists():
            return 0
        return sum(1 for path in self._dir.iterdir() if path.is_file())

    @property
    def nbytes(self) -> int:
        """The total size of the files, in bytes."""
        if not self._dir.exists():
            return 0
        total = 0
        for path in self._dir.iterdir():
            try:
                if path.is_file():
                    total += path.stat().st_size
            except OSError:
                continue
        return total

    def info(self) -> _CacheInfo:
        """Return the statistics that :func:`pyphi.cache.info` describes."""
        with self._lock:
            hits, misses = self.hits, self.misses
        return _CacheInfo(hits, misses, self.size, self.nbytes)


def _config_digest(snapshot: Any) -> bytes:
    """Return every option in ``formalism`` and ``numerics``, as bytes for the checksum.

    Options in ``infrastructure`` are left out, because they do not affect
    results.
    """
    return repr(
        (
            dataclasses.asdict(snapshot.formalism),
            dataclasses.asdict(snapshot.numerics),
        )
    ).encode()


def _identity(entry: Any) -> str | None:
    """Return what identifies a registered function or object and its version.

    What is part of PyPhi changes only with the version of PyPhi. Anything else
    needs a ``__pyphi_cache_id__``. Returns ``None`` if it does not have one.
    """
    if is_part_of_pyphi(entry):
        definition = entry if hasattr(entry, "__qualname__") else type(entry)
        # The line tells functions of the same name apart.
        line = getattr(getattr(entry, "__code__", None), "co_firstlineno", None)
        return f"{definition.__module__}.{definition.__qualname__}:{line}"
    identity = getattr(entry, "__pyphi_cache_id__", None)
    return f"extension:{identity}" if isinstance(identity, str) and identity else None


def _identities(formalism: Any) -> list[str] | None:
    """Return what identifies the functions that the settings name.

    Returns ``None`` if one of them has no identity.
    """
    identities = []
    for option, _, name, entry in registered_entries(formalism):
        if not option.startswith("iit."):
            continue
        for function in (entry, getattr(entry, "partition_measure", None)):
            if function is None:
                continue
            identity = _identity(function)
            if identity is None:
                _warn_bypass(
                    f"formalism.{option}={name!r} is not part of PyPhi and has no "
                    "__pyphi_cache_id__"
                )
                return None
            identities.append(f"{option}={identity}")
    return identities


def result_cache_key(system: Any, kind: str, snapshot: Any) -> str | None:
    """Return the name of the file for a result, or ``None`` if it cannot be cached.

    Parameters
    ----------
    system : System
        The system that is analyzed.
    kind : str
        The kind of result, ``"sia"`` or ``"ces"``.
    snapshot : ConfigSnapshot
        The settings.

    Returns
    -------
    str or None
        A checksum in hexadecimal. The module docstring says when there is none.
    """
    sha, dirty = _git_info()
    if dirty:
        _warn_bypass("PyPhi's code was changed since the last commit")
        return None
    identities = _identities(snapshot.formalism)
    if identities is None:
        return None
    version = f"git:{sha}" if sha is not None else f"v:{_pyphi_version()}"
    h = hashlib.blake2b(digest_size=32)
    h.update(system._fingerprint)
    h.update(kind.encode())
    h.update(_config_digest(snapshot))
    h.update(repr(identities).encode())
    h.update(version.encode())
    # A readable older document can lack alternatives available on a fresh
    # computation. Such entries must miss even under the same package version.
    h.update(f":format:{_get_serialize().FORMAT_VERSION}".encode())
    return h.hexdigest()


_RESULT_DISK_CACHE = DiskCache("disk.results", "results")


def maybe_disk_cached(system: Any, kind: str, user_kwargs: dict, compute: Any) -> Any:
    """Return a result from the disk cache, or compute it and save it there.

    Parameters
    ----------
    system : System
        The system that is analyzed. The result has its unit labels.
    kind : str
        The kind of result, ``"sia"`` or ``"ces"``.
    user_kwargs : dict
        The arguments with which the analysis was called.
    compute : callable
        A function without arguments that computes the result.

    Returns
    -------
    object
        The result. It is computed without the cache if the cache is off or
        cannot be used, for the reasons that the module docstring lists. A
        warning then says why.
    """
    from pyphi.conf import config

    if not config.infrastructure.disk_cache_results:
        return compute()
    unsupported = user_kwargs.keys() - {"progress", "parallel", "partition_scheme"}
    if unsupported:
        _warn_bypass(f"it depends on the arguments {', '.join(sorted(unsupported))}")
        return compute()
    key = result_cache_key(system, kind, config.snapshot())
    if key is None:
        return compute()
    hit = _RESULT_DISK_CACHE.get(key)
    if hit is not None:
        result = _decode_or_none(hit, unit_labels=system.unit_labels)
        if result is not None:
            return result
    result = compute()
    try:
        _RESULT_DISK_CACHE.put(key, _get_serialize().dumps(result, format="msgpack"))
    except Exception as exc:
        # The write is best-effort: never let a serialization or storage
        # failure destroy a freshly computed result.
        _warn_bypass(f"it could not be saved: {exc}")
    return result
