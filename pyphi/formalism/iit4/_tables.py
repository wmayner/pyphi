"""Whether φ can be found from tables of probabilities.

The searches of this package find φ over many partitions from tables of probabilities,
without evaluating the partitions one at a time. This gives the same result if the
version of IIT evaluates a partition in the standard way. A version that a user registers
can define its own ``evaluate_mechanism_partition``. Every partition is then evaluated.
"""

from __future__ import annotations

import contextlib
from collections.abc import Iterator
from contextvars import ContextVar
from typing import Any

from pyphi.conf import config
from pyphi.formalism.base import FORMALISM_REGISTRY
from pyphi.measures.distribution import generalized_intrinsic_difference
from pyphi.measures.distribution import resolve_system_measure
from pyphi.partition import directed_set_partitions
from pyphi.partition import system_partition_types

_ALLOWED: ContextVar[bool] = ContextVar("pyphi_iit4_tables", default=True)


@contextlib.contextmanager
def disabled() -> Iterator[None]:
    """Evaluate the partitions one at a time.

    The results are the same, so that the two methods can be compared. This applies to
    the calling thread, and not to the worker processes of a parallel computation.
    """
    token = _ALLOWED.set(False)
    try:
        yield
    finally:
        _ALLOWED.reset(token)


def enabled() -> bool:
    """Whether the version of IIT and :func:`disabled` allow the use of tables."""
    from .formalism import _IIT4Formalism

    version = type(FORMALISM_REGISTRY[config.formalism.iit.version])
    evaluate = getattr(version, "evaluate_mechanism_partition", None)
    standard = _IIT4Formalism.evaluate_mechanism_partition
    return _ALLOWED.get() and evaluate is standard


def compares_by_gid(measure: Any) -> bool:
    """Whether a measure compares probabilities by the generalized intrinsic difference.

    The intrinsic information, by which φₛ is computed in the 2026 version of IIT, does.
    """
    partition_measure = getattr(measure, "partition_measure", None) or measure
    return partition_measure is generalized_intrinsic_difference


def cover_system_partitions(scheme: str | None = None, measure: Any = None) -> bool:
    """Whether φ of a system over its partitions can be found from tables.

    Parameters
    ----------
    scheme : str, optional
        The partition scheme. By default, the configured one.
    measure : callable, optional
        The measure of φₛ. By default, the configured one.
    """
    iit = config.formalism.iit
    if not enabled():
        return False
    if measure is None:
        measure = resolve_system_measure(iit.system_phi_measure)
    return (
        (scheme or iit.system_partition_scheme) == "DIRECTED_SET_PARTITION"
        and system_partition_types["DIRECTED_SET_PARTITION"] is directed_set_partitions
        and compares_by_gid(measure)
    )
