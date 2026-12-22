"""Disk-backed content-addressed store for top-level results.

Persists serialized results to one file per key under
``DISK_CACHE_LOCATION``. Keys are opaque hex strings built by the key
module functions. Values are ``serialize``-encoded results. A truncated or
unreadable file decodes to ``None`` (a cache miss). The key includes the
scientific configuration, code version and serialization format version.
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
    """Lazily expose ``pyphi.serialize`` on first attribute access."""
    if name == "serialize":
        from pyphi import serialize as _serialize

        globals()["serialize"] = _serialize
        return _serialize
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


def _get_serialize() -> Any:
    """Return ``pyphi.serialize``, respecting module-level monkeypatches."""
    mod = globals().get("serialize")
    return mod if mod is not None else __getattr__("serialize")


def _decode_or_none(data: bytes, unit_labels: Any = None) -> Any | None:
    """Deserialize a stored result; ``None`` on any error (a cache miss).

    The key already accounts for code, configuration and format changes.
    ``unit_labels`` replaces the stored label frame, so a hit is decoded in
    the requesting system's labels.
    """
    try:
        return _get_serialize().loads(data, format="msgpack", unit_labels=unit_labels)
    except Exception:
        _warn_bypass("unreadable result file")
        return None


@lru_cache(maxsize=64)
def _warn_bypass(reason: str) -> None:
    """Report each fallback reason once per process."""
    log.warning("Disk result cache bypassed (%s). Computing the result.", reason)


class DiskCache:
    """A content-addressed file store satisfying the CachePolicy surface.

    Marked ``persistent``, so registry-wide :func:`pyphi.cache.clear_all` —
    whose purpose is recovering memory — leaves the durable files alone.
    Clear explicitly with :meth:`clear` or ``pyphi.cache.clear(name)``.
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
        if self._dir.exists():
            for path in self._dir.iterdir():
                if path.is_file():
                    path.unlink()

    @property
    def size(self) -> int:
        if not self._dir.exists():
            return 0
        return sum(1 for path in self._dir.iterdir() if path.is_file())

    @property
    def nbytes(self) -> int:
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
        with self._lock:
            hits, misses = self.hits, self.misses
        return _CacheInfo(hits, misses, self.size, self.nbytes)


def _config_digest(snapshot: Any) -> bytes:
    """Digest every formalism and numerics configuration field.

    Complete by construction: any field added to the formalism or numerics
    layers automatically enters the key. Infrastructure settings are excluded
    because they must not affect result values.
    """
    return repr(
        (
            dataclasses.asdict(snapshot.formalism),
            dataclasses.asdict(snapshot.numerics),
        )
    ).encode()


def _partition_identities(iit: Any, system_scheme: str | None) -> tuple[str, ...] | None:
    """Persistent identities of the selected mechanism and system generators.

    Built-in functions are versioned with PyPhi. An extension can supply a
    namespaced, versioned string in ``__pyphi_cache_id__``; its author must
    change that ID whenever the generator's semantics or dependencies change.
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
    """Return a persistent implementation identity for a registered callable."""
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
    """Persistent identities of the configured measures and normalizations."""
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
    """Hex cache key, or ``None`` if code, scheme, or measure lacks an ID.

    The code-version component is the git sha in a checkout, else the released
    pyphi version, so a code change that alters results changes the key.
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
    """Return a disk-cached result for ``compute()`` when it is safe to.

    Bypasses (just calls ``compute()``) when the cache is disabled, when the
    caller passed result-affecting kwargs the key cannot capture, or when the
    git tree is dirty (``result_cache_key`` returns ``None``). A hit is
    decoded with the requesting system's node labels (the key is label-free,
    so an equivalent system with different labels may have produced the
    entry).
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
