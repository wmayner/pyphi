# metrics/ces.py
"""Measures of the difference between two cause-effect structures.

In IIT 3.0, a system's Φ is the difference between its cause-effect structure
before and after its minimum information partition. The option
``config.formalism.iit.ces_measure`` selects how the difference is measured:

- ``EMD`` (:func:`emd`) is the extended earth mover's distance of Oizumi et al.
  (2014).
- ``SUM_SMALL_PHI`` (:func:`sum_small_phi`) is the difference between the summed φ
  of the two structures.

:func:`ces_distance` evaluates either of them. IIT 4.0 does not use these measures.
"""

from __future__ import annotations

import math
from collections.abc import Callable
from collections.abc import Sequence
from typing import TYPE_CHECKING

import numpy as np
from numpy.typing import NDArray

from pyphi import numerics
from pyphi.conf import config
from pyphi.registry import Registry
from pyphi.types import Repertoire

from . import distribution

if TYPE_CHECKING:
    from pyphi.models.ces import CauseEffectStructure
    from pyphi.models.distinction import Distinction
    from pyphi.models.distinctions import Distinctions
    from pyphi.system import System


class CESMeasureRegistry(Registry):
    """The registry for measures that compare two cause-effect structures.

    PyPhi's own registry is :data:`measures`. A registered measure can be given by
    name to :func:`ces_distance`. It cannot be selected in the configuration, because
    ``config.formalism.iit.ces_measure`` accepts only the measures that the selected
    version of IIT defines.

    Examples
    --------
    >>> registry = CESMeasureRegistry()
    >>> @registry.register("COUNT_DIFFERENCE")
    ... def count_difference(C1, C2, system=None):
    ...     return abs(len(C1) - len(C2))
    >>> registry["COUNT_DIFFERENCE"]([], [])
    0
    """

    # pylint: disable=arguments-differ

    desc = "distance functions between cause-effect structures"

    def __init__(self) -> None:
        super().__init__()
        self._asymmetric: list[str] = []

    def register(
        self, name: str, asymmetric: bool = False
    ) -> Callable[[Callable[..., float]], Callable[..., float]]:
        """Register the decorated function as a measure.

        The function takes the distinctions of the two structures and a keyword argument
        ``system``, the :class:`~pyphi.system.System` that they belong to, which it can
        ignore. It returns a number.

        Parameters
        ----------
        name : str
            The name to register the measure under.
        asymmetric : bool, optional
            Whether swapping the two structures changes the value.
            :meth:`asymmetric` lists the names of the measures for which it does.

        Returns
        -------
        callable
            The decorator, which returns the function itself.
        """

        def register_func(func: Callable[..., float]) -> Callable[..., float]:
            if asymmetric:
                if name not in self._asymmetric:
                    self._asymmetric.append(name)
            elif name in self._asymmetric:
                self._asymmetric.remove(name)
            self.store[name] = func
            return func

        return register_func

    def asymmetric(self) -> list[str]:
        """Return the names of the measures that were registered as asymmetric."""
        return list(self._asymmetric)


measures = CESMeasureRegistry()
"""The registered measures that compare two cause-effect structures."""


def emd_ground_distance(r1: Repertoire, r2: Repertoire) -> float:
    """Return the distance between two repertoires that :func:`emd` is built on.

    It is the measure named by ``config.formalism.iit.mechanism_phi_measure``.

    Parameters
    ----------
    r1, r2 : array_like
        The repertoires, of equal shape.

    Returns
    -------
    float
        The distance, rounded to ``config.numerics.precision`` decimal places.

    Raises
    ------
    ValueError
        If the configured measure is asymmetric, since :func:`emd` needs a distance
        that does not depend on the order of the two repertoires, or if it is not a
        measure between two distributions.
    """
    measure_name = config.formalism.iit.mechanism_phi_measure
    if measure_name in distribution.distribution_measures:
        measure = distribution.resolve_distribution_measure(measure_name)
        if getattr(measure, "asymmetric", False):
            raise ValueError(
                f"The repertoire measure {measure_name} is "
                "asymmetric and cannot be used as the ground distance for "
                "the system-level EMD"
            )
        return distribution.repertoire_distance(
            r1, r2, direction=None, repertoire_distance=measure
        )
    for registry in (
        distribution.stateful_distribution_measures,
        distribution.composite_measures,
    ):
        if measure_name in registry and getattr(
            registry[measure_name], "asymmetric", False
        ):
            raise ValueError(
                f"The repertoire measure {measure_name} is "
                "asymmetric and cannot be used as the ground distance for "
                "the system-level EMD"
            )
    measure = distribution.resolve_distribution_measure(measure_name)
    return distribution.repertoire_distance(
        r1, r2, direction=None, repertoire_distance=measure
    )


def emd_concept_distance(c1: Distinction, c2: Distinction, system: System) -> float:
    """Return the distance between two distinctions, called concepts in IIT 3.0.

    It is the distance between their cause repertoires plus the distance between
    their effect repertoires (:func:`emd_ground_distance`). Both repertoires are first
    expanded to the units in either purview, so that they can be compared.

    Parameters
    ----------
    c1, c2 : Distinction
        The distinctions.
    system : System
        The system that they belong to.

    Returns
    -------
    float
        The distance.
    """
    # Calculate the sum of the cause and effect EMDs, expanding the repertoires
    # to the combined purview of the two concepts, so that the EMD signatures
    # are the same size.
    assert c1.cause is not None
    assert c1.effect is not None
    assert c2.cause is not None
    assert c2.effect is not None
    cause_purview = (
        c1.cause.purview
        if c1.cause.purview == c2.cause.purview
        else tuple(sorted(set(c1.cause.purview) | set(c2.cause.purview)))
    )
    effect_purview = (
        c1.effect.purview
        if c1.effect.purview == c2.effect.purview
        else tuple(sorted(set(c1.effect.purview) | set(c2.effect.purview)))
    )
    return emd_ground_distance(
        system.expand_cause_repertoire(c1.cause.repertoire, new_purview=cause_purview),
        system.expand_cause_repertoire(c2.cause.repertoire, new_purview=cause_purview),
    ) + emd_ground_distance(
        system.expand_effect_repertoire(
            c1.effect.repertoire, new_purview=effect_purview
        ),
        system.expand_effect_repertoire(
            c2.effect.repertoire, new_purview=effect_purview
        ),
    )


def _emd_simple(
    C1: Sequence[Distinction], C2: Sequence[Distinction], system: System
) -> float:
    """Return the value of :func:`emd` when one structure only lacks some distinctions.

    The φ of each missing distinction moves to the null distinction.
    """
    # Make C1 refer to the bigger CES.
    if len(C2) > len(C1):
        C1, C2 = C2, C1
    destroyed = [c1 for c1 in C1 if not any(c1.emd_eq(c2) for c2 in C2)]
    null_distinction = system.null_distinction
    return sum(
        c.phi * emd_concept_distance(c, null_distinction, system) for c in destroyed
    )


def _emd(
    unique_C1: Sequence[Distinction], unique_C2: Sequence[Distinction], system: System
) -> float:
    """Return :func:`emd` when each structure has distinctions that the other lacks."""
    # Get the pairwise distances between the concepts in the unpartitioned and
    # partitioned CESs.
    distances = np.array(
        [[emd_concept_distance(i, j, system) for j in unique_C2] for i in unique_C1]
    )
    # We need distances from all concepts---in both the unpartitioned and
    # partitioned CESs---to the null concept, because:
    # - often a concept in the unpartitioned CES is destroyed by a
    #   cut (and needs to be moved to the null concept); and
    # - in certain cases, the partitioned system will have *greater* sum of
    #   small-phi, even though it has less big-phi, which means that some
    #   partitioned-CES concepts will be moved to the null concept.
    null_distinction = system.null_distinction
    distances_to_null = np.array(
        [
            emd_concept_distance(c, null_distinction, system)
            for ces in (unique_C1, unique_C2)
            for c in ces
        ]
    )
    # ~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~
    # Now we make the distance matrix, which will look like this:
    #
    #        C1       C2     0
    #    +~~~~~~~~+~~~~~~~~+~~~+
    #    |        |        |   |
    # C1 |   X    |    D   |   |
    #    |        |        |   |
    #    +~~~~~~~~+~~~~~~~~+ D |
    #    |        |        | n |
    # C2 |   D'   |    X   |   |
    #    |        |        |   |
    #    +~~~~~~~~+~~~~~~~~+~~~|
    #  0 |        Dn'      | X |
    #    +~~~~~~~~~~~~~~~~~~~~~+
    #
    # The diagonal blocks marked with an X are set to a value larger than any
    # pairwise distance between concepts. The transport marginals already
    # forbid within-CES moves (each CES's mass sits on its own rows/columns),
    # so the large value is a numerical safeguard rather than the mechanism.
    # The D block is filled with the pairwise distances between the two CESs,
    # and Dn is filled with the distances from each concept to the null
    # concept.
    N, M = len(unique_C1), len(unique_C2)
    # Add one to the side length for the null concept distances.
    distance_matrix: NDArray[np.float64] = np.empty([N + M + 1] * 2)
    # Ensure that concepts are never moved within their own CES.
    distance_matrix[:] = (
        max(float(np.max(distances)), float(np.max(distances_to_null))) + 1.0
    )
    # Set the top-right block to the pairwise CES distances.
    distance_matrix[:N, N:-1] = distances
    # Set the bottom-left block to the same, but transposed.
    distance_matrix[N:-1, :N] = distances.T
    # Do the same for the distances to the null concept.
    distance_matrix[-1, :-1] = distances_to_null
    distance_matrix[:-1, -1] = distances_to_null.T
    distance_matrix[-1, -1] = 0
    # ~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~
    # Construct the two phi distributions, with an entry at the end for the
    # null concept.
    d1 = [c.phi for c in unique_C1] + [0] * M + [0]
    d2 = [0] * N + [c.phi for c in unique_C2] + [0]
    # Balance the two phi signatures onto a common total mass by assigning each
    # side's deficit to its own null concept. Both signatures stay non-negative
    # (a valid optimal-transport problem) even when the partitioned constellation
    # carries more phi than the unpartitioned one, and the construction is
    # symmetric in the two constellations.
    sum1, sum2 = sum(d1), sum(d2)
    total = max(sum1, sum2)
    d1[-1] = total - sum1
    d2[-1] = total - sum2
    # The sum of the two signatures should be the same.
    assert numerics.eq(sum(d1), sum(d2))
    # Calculate!
    return distribution.EMD.compute(np.array(d1), np.array(d2), distance_matrix)


@measures.register("EMD")
def emd(C1: Distinctions, C2: Distinctions, system: System | None = None) -> float:
    """Return the extended earth mover's distance between two cause-effect structures.

    This is the least total cost of turning one structure into the other by moving φ
    between their distinctions. Moving one unit of φ costs the distance between the
    two distinctions (:func:`emd_concept_distance`). If one structure has more φ in
    total, the excess moves to the null distinction, whose cause and effect
    repertoires are the unconstrained ones. Oizumi et al. (2014) define Φ in this way.

    Parameters
    ----------
    C1, C2 : Distinctions
        The distinctions of the two structures.
    system : System
        The system that they belong to. It is required here.

    Returns
    -------
    float
        The distance, rounded to ``config.numerics.precision`` decimal places.

    Raises
    ------
    ValueError
        If ``system`` is not given.
    """
    if system is None:
        raise ValueError(
            "The EMD CES measure requires a ``system`` argument; "
            "pass ``system=`` through ``ces_distance``."
        )
    concepts_only_in_C1 = [c1 for c1 in C1 if not any(c1.emd_eq(c2) for c2 in C2)]
    concepts_only_in_C2 = [c2 for c2 in C2 if not any(c2.emd_eq(c1) for c1 in C1)]
    # If the only difference in the CESs is that some concepts
    # disappeared, then we don't need to use the EMD.
    if not concepts_only_in_C1 or not concepts_only_in_C2:
        dist = _emd_simple(C1, C2, system)
    else:
        dist = _emd(concepts_only_in_C1, concepts_only_in_C2, system)
    return round(dist, config.numerics.precision)


@measures.register("SUM_SMALL_PHI", asymmetric=True)
def sum_small_phi(
    C1: Distinctions | Sequence[Distinction],
    C2: Distinctions | Sequence[Distinction],
    system: System | None = None,  # noqa: ARG001
) -> float:
    """Return the difference between the summed φ of two structures, Σφ(C1) − Σφ(C2).

    It has a sign, so it is not a distance: it is negative when ``C2`` has the larger
    sum.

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
        The difference.
    """
    return math.fsum(_phis(C1)) - math.fsum(_phis(C2))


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
    from pyphi.models.ces import CauseEffectStructure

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
    minimum information partition, in that order.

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
        The value of the measure, rounded to ``config.numerics.precision`` decimal
        places. ``"EMD"`` is a distance: it is 0 for equal structures, positive
        otherwise, and does not depend on their order. ``"SUM_SMALL_PHI"`` has a
        sign: it is positive when the first structure has the larger summed φ.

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
    return round(dist, config.numerics.precision)
