"""Measures of the difference between two cause-effect structures.

In IIT 3.0, a system's Φ is the difference between its cause-effect structure
before and after its minimum information partition. The option
``config.formalism.iit.ces_measure`` selects how the difference is measured:

- ``EMD`` (:func:`emd`) is the extended earth mover's distance of Oizumi et al.
  (2014).
- ``SUM_SMALL_PHI`` (:func:`sum_small_phi`) is the absolute difference between the
  summed φ of the two structures, as in Gomez et al. (2021).

:func:`ces_distance` evaluates either of them. IIT 4.0 does not use these measures.
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from typing import TYPE_CHECKING

from pyphi.conf import config
from pyphi.direction import Direction
from pyphi.exceptions import ConfigurationError
from pyphi.measures.protocols import MeasureRegistry
from pyphi.models.ces import CauseEffectStructure

from . import distribution

if TYPE_CHECKING:
    from pyphi.measures.protocols import DistributionMeasure
    from pyphi.models.distinction import Distinction
    from pyphi.models.distinctions import Distinctions
    from pyphi.system import System


measures = MeasureRegistry("distances between cause-effect structures")
"""The registered measures that compare two cause-effect structures.

A measure takes the distinctions of the two structures and a keyword argument
``system``, the :class:`~pyphi.system.System` that they belong to, which it can ignore.
It returns a number. A registered measure can be given by name to :func:`ces_distance`.
It cannot be selected in the configuration, because
``config.formalism.iit.ces_measure`` accepts only the measures that the selected version
of IIT defines.
"""


def _ground_distance() -> DistributionMeasure:
    """Return the measure of the distance between two repertoires for :func:`emd`.

    It is the one named by ``config.formalism.iit.mechanism_phi_measure``.

    Raises
    ------
    ConfigurationError
        If the measure depends on the order of the two repertoires.
    """
    name = config.formalism.iit.mechanism_phi_measure
    measure = distribution.resolve_distribution_measure(name)
    if getattr(measure, "asymmetric", False):
        raise ConfigurationError(
            f"ces_measure='EMD' uses mechanism_phi_measure={name!r} as the distance "
            f"between two concepts, but this measure is not symmetric. Fix: set "
            f"formalism.iit.ces_measure='SUM_SMALL_PHI'."
        )
    return measure


@measures.register("EMD")
def emd(
    C1: Distinctions | Sequence[Distinction],
    C2: Distinctions | Sequence[Distinction],
    system: System | None = None,
) -> float:
    """Return the extended earth mover's distance between two cause-effect structures.

    This is the least total cost of turning one structure into the other by moving φ
    between their distinctions, called concepts in IIT 3.0. Moving one unit of φ costs
    the distance between the two concepts. If one structure has more φ in total, the
    excess moves to the null concept, whose cause and effect repertoires are the
    unconstrained ones. Oizumi et al. (2014) define Φ in this way.

    Parameters
    ----------
    C1, C2 : Distinctions or sequence of Distinction
        The distinctions of the two structures.
    system : System
        The system that they belong to. It is required here.

    Returns
    -------
    float
        The distance.

    Raises
    ------
    ValueError
        If ``system`` is not given.
    ConfigurationError
        If the configured measure between repertoires is not symmetric.

    Notes
    -----
    The distance between two concepts is the distance between their cause repertoires
    plus that between their effect repertoires, by the measure that
    ``config.formalism.iit.mechanism_phi_measure`` names. The repertoires are first
    extended to all the units of the system, because the space of concepts has an axis
    for every past and future state of the system. This matters only for a measure
    that changes if an unconstrained unit is added, such as ``PSQ2``.
    """
    if system is None:
        raise ValueError(
            "The EMD CES measure requires a ``system`` argument; "
            "pass ``system=`` through ``ces_distance``."
        )
    measure = _ground_distance()
    # A unit in neither purview doesn't change the earth mover's distance between two
    # repertoires. Without it, the distance is found faster.
    only_purviews = config.formalism.iit.mechanism_phi_measure == "EMD"

    def distance(c1: Distinction, c2: Distinction) -> float:
        total = 0.0
        for direction in Direction.both():
            m1, m2 = c1[direction], c2[direction]
            units = sorted({*m1.purview, *m2.purview}) if only_purviews else None
            r1, r2 = (
                system.expand_repertoire(direction, m.repertoire, units)
                for m in (m1, m2)
            )
            total += distribution.repertoire_distance(r1, r2, direction, measure)
        return total

    # The φ of a concept that both structures have stays where it is.
    moved = [
        [c for c in ours if not any(c.emd_eq(other) for other in theirs)]
        for ours, theirs in ((C1, C2), (C2, C1))
    ]
    points = [[*concepts, system.null_distinction] for concepts in moved]
    cost = [[distance(c1, c2) for c2 in points[1]] for c1 in points[0]]
    # The null concept, the last one, takes up the difference in total φ.
    total = max(math.fsum(_phis(concepts)) for concepts in moved)
    phis = [[*_phis(concepts), total - math.fsum(_phis(concepts))] for concepts in moved]
    return distribution.EMD.compute(phis[0], phis[1], cost)


@measures.register("SUM_SMALL_PHI")
def sum_small_phi(
    C1: Distinctions | Sequence[Distinction],
    C2: Distinctions | Sequence[Distinction],
    system: System | None = None,  # noqa: ARG001
) -> float:
    """Return the absolute difference between the summed φ of two structures.

    It compares only the sums, so it can be 0 for two structures that differ.

    Parameters
    ----------
    C1, C2 : Distinctions or sequence of Distinction
        The distinctions of the two structures.
    system : System, optional
        Ignored. It is accepted so that every measure can be called in the same
        way.

    Returns
    -------
    float
        The absolute difference.

    Notes
    -----
    Gomez et al. (2021, Section 5.2) evaluate Φ "based on the absolute sum of ϕ lost
    from the CES under the system's minimum information partition". A partition can also
    add φ. This counts in the same way, because Φ is a distance between the structures
    before and after the partition (Oizumi et al. 2014, Eq. 11).

    The code of Gomez et al., in the branch ``nonbinary`` of PyPhi's repository, also
    takes the partition with the smallest absolute difference. But its Φ keeps the sign
    of the difference, and a system with a negative Φ is not a complex there. For an
    analysis ``sia``, the difference with its sign is
    ``sia.distinctions.sum_phi() - sia.partitioned_distinctions.sum_phi()``.
    """
    return abs(math.fsum(_phis(C1)) - math.fsum(_phis(C2)))


def _phis(distinctions: Distinctions | Sequence[Distinction]) -> tuple[float, ...]:
    """Return the φ of each distinction, in order."""
    phis = getattr(distinctions, "phis", None)
    if phis is None:
        return tuple(distinction.phi for distinction in distinctions)
    return phis


def _distinctions_of(
    structure: CauseEffectStructure | Distinctions | Sequence[Distinction],
) -> Distinctions | Sequence[Distinction]:
    """Return a structure's distinctions, or the argument itself if it is not one."""
    if isinstance(structure, CauseEffectStructure):
        return structure.distinctions
    return structure


def ces_distance(
    C1: CauseEffectStructure | Distinctions | Sequence[Distinction],
    C2: CauseEffectStructure | Distinctions | Sequence[Distinction],
    measure: str | None = None,
    *,
    system: System | None = None,
) -> float:
    """Return the difference between two cause-effect structures by a given measure.

    Only the distinctions of the structures are compared, not their relations. Under
    IIT 3.0, a system's Φ is this value for its distinctions before and after its
    minimum information partition.

    Parameters
    ----------
    C1, C2 : CauseEffectStructure, Distinctions or sequence of Distinction
        The structures, or their distinctions.
    measure : str, optional
        The name of a measure in :data:`measures`. ``None`` uses
        ``config.formalism.iit.ces_measure``.
    system : System, optional
        The system that the structures belong to. ``"EMD"`` requires it, and
        ``"SUM_SMALL_PHI"`` ignores it.

    Returns
    -------
    float
        The value of the measure. ``"EMD"`` and ``"SUM_SMALL_PHI"`` are never negative
        and do not depend on the order of the structures. ``"SUM_SMALL_PHI"`` can be 0
        for structures that differ.

    Raises
    ------
    KeyError
        If no measure has that name.
    ValueError
        If ``"EMD"`` is evaluated without a ``system``.
    """
    measure_name: str = config.formalism.iit.ces_measure if measure is None else measure
    dist: float = measures[measure_name](
        _distinctions_of(C1), _distinctions_of(C2), system=system
    )
    return float(dist)
