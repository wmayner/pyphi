"""Workers use the functions that the user registered in the calling process."""

import functools
import importlib

import numpy as np
import pytest

from pyphi import examples
from pyphi.conf import config
from pyphi.conf import presets
from pyphi.conf.registered import REGISTRIES
from pyphi.measures.distribution import distribution_measures
from pyphi.models.partitions import JointPartition
from pyphi.models.partitions import Part
from pyphi.parallel import map_reduce
from pyphi.partition import partition_types
from pyphi.registry import InstanceRegistry

OPTIONS = [
    (section, option) for section, options in REGISTRIES.items() for option in options
]


def _entry(section, option):
    """Return the registry entry that an option names, and where it is."""
    value = getattr(getattr(config.formalism, section), option)
    name = value if isinstance(value, str) else value[0]
    for module, attribute in REGISTRIES[section][option]:
        registry = getattr(importlib.import_module(module), attribute)
        if name in registry:
            return registry, name
    raise LookupError(name)


def _comes_from_the_user(_item, section, option):
    registry, name = _entry(section, option)
    return hasattr(registry[name], "from_the_user")


def _users_version(registry, name):
    """Return a variant of an entry that behaves like it."""
    original = registry[name]
    if isinstance(registry, InstanceRegistry):
        return type("Variant", (type(original),), {"from_the_user": True})()

    @functools.wraps(original)
    def variant(*args, **kwargs):
        return original(*args, **kwargs)

    variant.from_the_user = True
    return variant


def _in_workers(function, backend, **map_kwargs):
    with config.override(parallel_workers=2):
        return map_reduce(
            function,
            [0, 1],
            backend=backend,
            parallel=True,
            chunksize=1,
            progress=False,
            map_kwargs=map_kwargs,
        )


@pytest.mark.parametrize("backend", ["process", "dask"])
@pytest.mark.parametrize(("section", "option"), OPTIONS)
def test_workers_use_what_the_user_registered(
    section, option, backend, monkeypatch, request
):
    """The workers follow each change, although their processes stay the same."""
    if backend == "dask":
        request.getfixturevalue("dask_client")
    registry, name = _entry(section, option)
    arguments = {"section": section, "option": option}
    with monkeypatch.context() as patch:
        patch.setitem(registry.store, name, _users_version(registry, name))
        assert _in_workers(_comes_from_the_user, backend, **arguments) == [True, True]
    assert _in_workers(_comes_from_the_user, backend, **arguments) == [False, False]


def test_workers_in_the_same_process_change_no_registry(local_tcp):
    """The workers of a Dask cluster can be threads of the calling process."""
    distributed = pytest.importorskip("distributed")
    before = {entry: _entry(*entry)[0].store.copy() for entry in OPTIONS}
    with (
        distributed.LocalCluster(
            n_workers=2, processes=False, dashboard_address="127.0.0.1:0"
        ) as cluster,
        distributed.Client(cluster),
    ):
        assert _in_workers(abs, "dask") == [0, 1]
    for entry, store in before.items():
        now = _entry(*entry)[0].store
        assert all(now[name] is value for name, value in store.items()), entry


def _total_difference(p, q):
    return float(np.abs(np.asarray(p) - np.asarray(q)).sum())


def _is_asymmetric(_item):
    return distribution_measures["TOTAL_DIFFERENCE"].asymmetric


def test_workers_know_the_properties_of_a_measure(monkeypatch):
    """Pickle sends only the name of a function that is defined in a module."""
    monkeypatch.setattr(distribution_measures, "store", {**distribution_measures.store})
    distribution_measures.register("TOTAL_DIFFERENCE", asymmetric=True)(
        _total_difference
    )
    with (
        config.override(validate_config=False),
        config.override({"iit.mechanism_phi_measure": "TOTAL_DIFFERENCE"}),
    ):
        assert _in_workers(_is_asymmetric, "process") == [True, True]


def test_distinctions_with_a_registered_partition_scheme(monkeypatch):
    monkeypatch.setattr(partition_types, "store", {**partition_types.store})

    @partition_types.register("COMPLETE_ONLY")
    def complete_only(mechanism, purview, unit_labels=None):
        yield JointPartition(
            Part(mechanism, ()), Part((), purview), unit_labels=unit_labels
        )

    level = {"parallel": True, "sequential_threshold": 1, "chunksize": 1}
    with (
        config.override(
            **presets.iit4_2023,
            parallel_workers=2,
            parallel_distinction_evaluation=level,
        ),
        config.override({"iit.mechanism_partition_scheme": "COMPLETE_ONLY"}),
    ):
        expected = examples.basic_system().all_distinctions(parallel=False)
        assert examples.basic_system().all_distinctions(parallel=True) == expected
