"""The cache of complete results on disk.

If ``pyphi.config.disk_cache_results`` is ``True``, each system irreducibility
analysis and cause-effect structure is saved in ``__pyphi_cache__/results`` in
the working directory. When the same one is requested again, also by another
process, it is loaded from there.

The name of a file is a checksum of everything that the result depends on: the
system, the options in ``formalism`` and ``numerics``, the version of PyPhi and
the format of the file. In some cases there is no such checksum, and the result
is computed without the cache, with a warning in the log:

- PyPhi runs from a repository with uncommitted changes.
- The settings select a measure or a partition scheme that is not part of PyPhi.
  A function can be given a ``__pyphi_cache_id__``, a string that must change
  when the function does, so that its results can be cached.
- The analysis is called with arguments other than ``partition_scheme``,
  ``parallel`` and ``progress``.

A file that cannot be read is ignored, and its result is computed again.
"""

from __future__ import annotations

import dataclasses
import hashlib
import logging
import os
import threading
import uuid
from functools import lru_cache
from pathlib import Path
from typing import Any

from pyphi import constants
from pyphi.cache.cache_utils import _CacheInfo
from pyphi.cache.registry import register as _register_policy
from pyphi.provenance import _git_info
from pyphi.provenance import _pyphi_version

log = logging.getLogger(__name__)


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
        _warn_bypass("unreadable result file")
        return None


@lru_cache(maxsize=64)
def _warn_bypass(reason: str) -> None:
    """Log that the disk cache is not used, once for each reason."""
    log.warning("Disk result cache bypassed (%s). Computing the result.", reason)


class DiskCache:
    """A cache that keeps each entry in a file.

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
        """Return the contents of an entry, or ``None`` if it cannot be read."""
        try:
            data = (self._dir / key).read_bytes()
        except FileNotFoundError:
            with self._lock:
                self.misses += 1
            return None
        except OSError as exc:
            _warn_bypass(f"read failed: {exc.strerror}")
            with self._lock:
                self.misses += 1
            return None
        with self._lock:
            self.hits += 1
        return data

    def put(self, key: str, data: bytes) -> None:
        """Write an entry. Other processes see the complete file or no file."""
        self._dir.mkdir(parents=True, exist_ok=True)
        # The temp name is unique per call, not just per process: two threads
        # writing the same key must not collide on the temp path.
        tmp = self._dir / f".{key}.{os.getpid()}.{uuid.uuid4().hex}.tmp"
        try:
            tmp.write_bytes(data)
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


def _partition_identities(iit: Any, system_scheme: str | None) -> tuple[str, ...] | None:
    """Return names that identify the partition schemes and their versions.

    A scheme that is part of PyPhi changes only with the version of PyPhi. Any
    other needs a ``__pyphi_cache_id__``, which its author has to change
    whenever the scheme gives different partitions. Returns ``None`` if it does
    not have one.
    """
    from pyphi import partition

    identities = []
    for registry, name in (
        (partition.partition_types, iit.mechanism_partition_scheme),
        (partition.system_partition_types, system_scheme or iit.system_partition_scheme),
    ):
        generator = registry[name]
        # Check identity against the module binding. Decorators can copy a
        # built-in's name and qualname onto an unrelated replacement.
        builtin = next(
            (key for key, obj in vars(partition).items() if obj is generator), None
        )
        if builtin is not None and getattr(generator, "__globals__", None) is vars(
            partition
        ):
            identities.append(f"pyphi.partition.{builtin}")
        else:
            identity = getattr(generator, "__pyphi_cache_id__", None)
            if not isinstance(identity, str) or not identity:
                _warn_bypass(
                    f"partition scheme {name!r} has no persistent implementation ID"
                )
                return None
            identities.append(f"extension:{identity}")
    return tuple(identities)


def _registry_callable_identity(
    obj: Any, module: Any, *, kind: str, name: str
) -> str | None:
    """Return a name that identifies a measure or similar function and its version.

    Returns ``None`` for a function that is not part of PyPhi and has no
    ``__pyphi_cache_id__``.
    """
    target = getattr(obj, "func", obj)
    while hasattr(target, "__wrapped__"):
        target = target.__wrapped__
    if (
        getattr(target, "__globals__", None) is vars(module)
        and getattr(target, "__module__", None) == module.__name__
    ):
        qual = getattr(target, "__qualname__", getattr(target, "__name__", name))
        return f"{module.__name__}.{qual}:{name}"
    identity = getattr(obj, "__pyphi_cache_id__", None) or getattr(
        target, "__pyphi_cache_id__", None
    )
    if not isinstance(identity, str) or not identity:
        _warn_bypass(f"{kind} {name!r} has no persistent implementation ID")
        return None
    return f"extension:{identity}"


def _lookup_distribution_measure(name: str, dist_mod: Any) -> Any:
    for registry in (
        dist_mod.composite_measures,
        dist_mod.state_aware_measures,
        dist_mod.stateful_distribution_measures,
        dist_mod.distribution_measures,
    ):
        if name in registry:
            return registry[name]
    return None


def _measure_identities(iit: Any) -> tuple[str, ...] | None:
    """Return names that identify the measures and similar functions in the settings.

    Returns ``None`` if one of them has no such name.
    """
    import pyphi.relations as rel_mod
    from pyphi.measures import ces as ces_mod
    from pyphi.measures import distribution as dist_mod
    from pyphi.models import state_specification as spec_mod
    from pyphi.relations import relation_computations

    identities: list[str] = []
    dist_checks = [
        ("mechanism measure", iit.mechanism_phi_measure),
        ("system measure", iit.system_phi_measure),
        ("specification measure", iit.specification_measure),
    ]
    for kind_label, name in dist_checks:
        entry = _lookup_distribution_measure(name, dist_mod)
        if entry is None:
            continue
        sub_objects = [
            obj
            for obj in (
                getattr(entry, "partition_measure", None),
                getattr(entry, "differentiation_measure", None),
            )
            if obj is not None
        ]
        if sub_objects:
            sub_ids = []
            for sub in sub_objects:
                sub_id = _registry_callable_identity(
                    sub, dist_mod, kind=kind_label, name=name
                )
                if sub_id is None:
                    return None
                sub_ids.append(sub_id)
            identities.append(f"{kind_label}:{'+'.join(sub_ids)}")
            continue
        ident = _registry_callable_identity(entry, dist_mod, kind=kind_label, name=name)
        if ident is None:
            return None
        identities.append(f"{kind_label}:{ident}")

    other_checks = [
        ("CES measure", iit.ces_measure, ces_mod.measures, ces_mod),
        (
            "phi normalization",
            iit.distinction_phi_normalization,
            spec_mod.distinction_phi_normalizations,
            spec_mod,
        ),
        (
            "relation computation",
            iit.relation_computation,
            relation_computations,
            rel_mod,
        ),
    ]
    for kind_label, name, registry, module in other_checks:
        if name not in registry:
            continue
        ident = _registry_callable_identity(
            registry[name], module, kind=kind_label, name=name
        )
        if ident is None:
            return None
        identities.append(f"{kind_label}:{ident}")
    return tuple(identities)


def result_cache_key(
    system: Any, kind: str, snapshot: Any, *, partition_scheme: str | None = None
) -> str | None:
    """Return the name of the file for a result, or ``None`` if it cannot be cached.

    Parameters
    ----------
    system : System
        The system that is analyzed.
    kind : str
        The kind of result, ``"sia"`` or ``"ces"``.
    snapshot : ConfigSnapshot
        The settings.
    partition_scheme : str, optional
        The partition scheme for the system, if it is not the one in the
        settings.

    Returns
    -------
    str or None
        A checksum in hexadecimal. The module docstring says when there is none.
    """
    sha, dirty = _git_info()
    if dirty:
        _warn_bypass("modified PyPhi working tree")
        return None
    identities = _partition_identities(snapshot.formalism.iit, partition_scheme)
    if identities is None:
        return None
    measure_ids = _measure_identities(snapshot.formalism.iit)
    if measure_ids is None:
        return None
    if sha is not None:
        version = f"git:{sha}"
    else:
        version = f"v:{_pyphi_version()}"
    h = hashlib.blake2b(digest_size=32)
    h.update(system._fingerprint)
    h.update(kind.encode())
    h.update(_config_digest(snapshot))
    h.update(repr(identities).encode())
    h.update(repr(measure_ids).encode())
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
        cannot be used, for the reasons that the module docstring lists. If it
        cannot be saved, this is only logged.
    """
    from pyphi.conf import config

    if not config.infrastructure.disk_cache_results:
        return compute()
    unsupported = user_kwargs.keys() - {"progress", "parallel", "partition_scheme"}
    if unsupported:
        _warn_bypass("result-affecting arguments: " + ", ".join(sorted(unsupported)))
        return compute()
    options = {k: v for k, v in user_kwargs.items() if k == "partition_scheme"}
    key = result_cache_key(system, kind, config.snapshot(), **options)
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
    except Exception:
        # The write is best-effort: never let a serialization or storage
        # failure destroy a freshly computed result.
        log.warning(
            "disk result cache write failed; returning the result uncached",
            exc_info=True,
        )
    return result
