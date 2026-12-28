"""PyPhi's own partitions provide what :mod:`pyphi.protocols` requires."""

from __future__ import annotations

from pyphi import partition
from pyphi import protocols


def test_every_scheme_generates_partitions_with_the_required_members():
    for name, scheme in partition.partition_types.items():
        part = next(iter(scheme((0, 1), (0, 1))))
        assert isinstance(part, protocols.MechanismPartition), (name, type(part))
    for name, scheme in partition.system_partition_types.items():
        part = next(iter(scheme((0, 1, 2))))
        assert isinstance(part, protocols.SystemPartitionLike), (name, type(part))
