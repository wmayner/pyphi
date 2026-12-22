"""Contract tests pinning runtime-checkable Protocols in :mod:`pyphi.protocols`
against every concrete class and registered callable they describe.
"""

from __future__ import annotations

from pyphi import examples
from pyphi import measures
from pyphi import partition
from pyphi import protocols


def test_system_satisfies_public_and_repertoire_protocols():
    system = examples.basic_system()
    assert isinstance(system, protocols.SystemPublicInterface)
    assert isinstance(system, protocols.RepertoireProvider)
    for attr in protocols.SystemInternalInterface.__annotations__:
        assert hasattr(system, attr), f"System missing internal contract attr {attr!r}"
        assert attr in protocols.PUBLIC_SYSTEM_ATTRS


def test_mechanism_partition_schemes_satisfy_protocols():
    for name, scheme in partition.partition_types.items():
        assert isinstance(scheme, protocols.MechanismPartitionScheme), name
        part = next(iter(scheme((0, 1), (0, 1))))
        assert isinstance(part, protocols.MechanismPartition), (name, type(part))


def test_system_partition_schemes_satisfy_protocols():
    for name, scheme in partition.system_partition_types.items():
        assert isinstance(scheme, protocols.SystemPartitionScheme), name
        part = next(iter(scheme((0, 1, 2))))
        assert isinstance(part, protocols.SystemPartitionLike), (name, type(part))


def test_distribution_measures_satisfy_distance_metric_protocol():
    for name, measure in measures.distribution.distribution_measures.items():
        assert isinstance(measure, protocols.DistanceMetric), name
