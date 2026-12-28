# metrics/distribution.py
"""Measures of the difference between probability distributions.

A φ value measures how much a probability distribution changes when a mechanism
or system is partitioned. The functions here compute that change. Each one is
registered under the name that selects it in the configuration:

- Under IIT 4.0, ``GENERALIZED_INTRINSIC_DIFFERENCE``
  (:func:`generalized_intrinsic_difference`) gives the φ of mechanisms. That
  measure or ``INTRINSIC_INFORMATION`` (:func:`intrinsic_information`) gives φₛ.
- Under IIT 3.0, the default is ``EMD``, the earth mover's distance (:func:`emd`).
- For actual causation, the choices are ``PMI``
  (:func:`pointwise_mutual_information`) and ``WPMI``
  (:func:`weighted_pointwise_mutual_information`).

Logarithms of probability ratios are in bits. Weighted by the probability of a
single state, they are in intrinsic bits, or ibits (Albantakis et al. 2023).

Notes
-----
To add a measure, register a function with the registry for its kind, such as
:data:`distribution_measures` or :data:`composite_measures`. The function can then be
called directly. Under IIT 3.0, its name can also be given as the
``repertoire_distance`` of :meth:`System.cause_info <pyphi.system.System.cause_info>`
and :meth:`System.effect_info <pyphi.system.System.effect_info>`.

The configuration accepts only the measures that the selected version of IIT
defines, because any other measure gives a different quantity from that version's
φ. To compute φ with a new measure, also register a formalism that accepts it, and
select both::

    from pyphi.formalism.base import FORMALISM_REGISTRY
    from pyphi.formalism.iit4.formalism import IIT4_2023Formalism
    from pyphi.measures.distribution import composite_measures

    @composite_measures.register("MY_MEASURE")
    def my_measure(
        forward_repertoire,
        partitioned_forward_repertoire,
        selectivity_repertoire,
        state=None,
    ):
        ...

    class MyFormalism(IIT4_2023Formalism):
        name = "MY_IIT_4_0"
        compatible_measures = IIT4_2023Formalism.compatible_measures | {"MY_MEASURE"}
        compatible_mechanism_measures = frozenset({"MY_MEASURE"})

    FORMALISM_REGISTRY.register("MY_IIT_4_0", MyFormalism())

    options = {"iit.version": "MY_IIT_4_0", "mechanism_phi_measure": "MY_MEASURE"}
    with pyphi.config.override(**pyphi.iit4_2023), pyphi.config.override(options):
        ...
"""

from __future__ import annotations

import functools
import inspect
import math
import warnings
from collections.abc import Callable
from collections.abc import Iterable
from contextlib import ContextDecorator
from math import frexp
from math import inf
from math import log1p
from math import log2
from typing import Any

import numpy as np
from numpy.typing import ArrayLike

from pyphi import numerics
from pyphi import utils
from pyphi import validate
from pyphi.cache import joblib_memory
from pyphi.cache import registry as _cache_registry
from pyphi.cache.policy import _FunctoolsCacheAdapter
from pyphi.conf import config
from pyphi.direction import Direction
from pyphi.distribution import flatten
from pyphi.distribution import marginal
from pyphi.distribution import marginal_zero
from pyphi.exceptions import MissingOptionalDependenciesError
from pyphi.measures.protocols import CompositeMeasure
from pyphi.measures.protocols import DistributionMeasure
from pyphi.measures.protocols import StateAwareMeasure
from pyphi.measures.protocols import StatefulDistributionMeasure
from pyphi.measures.protocols import satisfies_composite_measure
from pyphi.measures.protocols import satisfies_distribution_measure
from pyphi.measures.protocols import satisfies_state_aware_measure
from pyphi.measures.protocols import satisfies_stateful_distribution_measure
from pyphi.registry import Registry
from pyphi.types import Repertoire
from pyphi.types import State

_LN_OF_2 = math.log(2.0)

# The smallest positive normal float64. A quotient below it is subnormal or
# zero and has lost some or all of its significant bits.
_SMALLEST_NORMAL = float(np.finfo(np.float64).tiny)
# |log₂| of every normal positive float64 is at most 1024, and at most 1022
# for the smallest; a logarithm within ±1022 came from a normal quotient.
_LOG2_NORMAL_BOUND = 1022.0


def _log2_ratio_by_exponent(p: Any, q: Any) -> Any:
    """Return log₂(p / q) for each pair, computed without the quotient p / q.

    This is for quotients that are too large or too small for a float. Each argument is
    split into a mantissa, at least 0.5 and less than 1, and a binary exponent. The
    result is log₂ of the quotient of the mantissas plus the difference of the exponents.

    Parameters
    ----------
    p, q : float or numpy.ndarray
        Positive numbers. They can be smaller than the smallest normal float.

    Returns
    -------
    float or numpy.ndarray
        log₂(p / q).

    Notes
    -----
    For quotients outside the range of a float, the result is accurate to about one unit
    in its last place. For a quotient near 1 it is not, because the two terms can nearly
    cancel.

    The direct form ``log2(p / q)`` fails outside that range: ``0.5 / 2**-1074`` is
    ``inf``, although the logarithm is 1073, and a quotient that is too small gives
    ``-inf`` or a logarithm that is correct to only a few digits.
    """
    mantissa_p, exponent_p = np.frexp(p)
    mantissa_q, exponent_q = np.frexp(q)
    return np.log2(mantissa_p / mantissa_q) + (exponent_p - exponent_q)


# ---------------------------------------------------------------------------
# Alphabet-support helpers
# ---------------------------------------------------------------------------


def _any_alphabet(_alphabet_sizes: tuple[int, ...]) -> bool:
    """Return ``True`` for units with any numbers of states."""
    return True


class DistanceResult(float):
    """A distance or φ value that also records how it was computed.

    It is a :class:`float`, so it can be compared and used in arithmetic like any
    other number. Each keyword argument given when it is created becomes an
    attribute, such as the name of the measure in ``method``.

    Parameters
    ----------
    value : float
        The number.
    **kwargs
        What to record, with one attribute per keyword argument.

    Notes
    -----
    Copies, and the results of :func:`min` and :func:`max`, keep the attributes.
    Arithmetic returns an ordinary ``float`` without them. Comparisons are exact.
    Where PyPhi treats values within ``config.numerics.precision`` as equal, it uses
    the functions of :mod:`pyphi.numerics` instead.

    Examples
    --------
    >>> from pyphi.measures.distribution import DistanceResult
    >>> result = DistanceResult(0.5, method="EMD")
    >>> result.method
    'EMD'
    >>> result > 0.3
    True
    >>> min(result, DistanceResult(0.3, method="L1")).method
    'L1'
    >>> result + 0.3
    0.8
    """

    def __new__(cls, value, **kwargs):
        instance = super().__new__(cls, value)
        for key, val in kwargs.items():
            setattr(instance, key, val)
        return instance

    def _public_aux_data(self) -> dict:
        """Return the attached attributes that do not start with an underscore."""
        return {k: v for k, v in self.__dict__.items() if not k.startswith("_")}

    def __repr__(self):
        aux_data = self._public_aux_data()
        if aux_data:
            aux_str = ", ".join(f"{k}={v!r}" for k, v in aux_data.items())
            return f"DistanceResult({float(self)}, {aux_str})"
        return f"DistanceResult({float(self)})"

    def __str__(self):
        """Return the number, formatted as in PyPhi's displays."""
        from pyphi.models import fmt

        return fmt.fmt_number(float(self))

    def __copy__(self):
        """Return a copy with the same attributes."""
        return DistanceResult(float(self), **self._public_aux_data())

    def __deepcopy__(self, memo):
        """Return a copy with copies of the attributes."""
        import copy

        aux_data = {
            k: copy.deepcopy(v, memo) for k, v in self._public_aux_data().items()
        }
        return DistanceResult(float(self), **aux_data)

    @classmethod
    def values_array(
        cls, results: Iterable[DistanceResult], dtype: Any = None
    ) -> np.ndarray:
        """Return the numbers of several results, as a one-dimensional array.

        The results' attributes are not kept.

        Parameters
        ----------
        results : iterable of DistanceResult
            The results.
        dtype : numpy.typing.DTypeLike, optional
            The type of the array's elements. ``None`` gives ``float64``.

        Returns
        -------
        numpy.ndarray
            One number per result, in order.

        Examples
        --------
        >>> results = [DistanceResult(0.5, method="EMD"), DistanceResult(0.3)]
        >>> DistanceResult.values_array(results)
        array([0.5, 0.3])
        """
        import numpy as np

        if dtype is None:
            dtype = np.float64
        return np.fromiter((float(r) for r in results), dtype=dtype)


class OptionalEMD:
    """The solver for the earth mover's distance, from the optional ``ot`` package.

    ``ot`` is Python Optimal Transport (POT). It is imported when it is first
    needed.
    """

    def __init__(self) -> None:
        self._ot = None

    @property
    def ot(self) -> Any:
        """The ``ot`` package.

        Raises
        ------
        ModuleNotFoundError
            If it is not installed.
        """
        if self._ot is None:
            try:
                with warnings.catch_warnings():
                    # Some POT releases compile with invalid escape sequences
                    # the first time they are imported.
                    warnings.simplefilter("ignore", SyntaxWarning)
                    import ot

                self._ot = ot
            except ModuleNotFoundError as exc:
                raise ModuleNotFoundError(
                    MissingOptionalDependenciesError.MSG.format(dependencies="emd")
                ) from exc
        return self._ot

    def compute(self, first_histogram, second_histogram, distance_matrix) -> float:
        """Return the earth mover's distance between two histograms.

        Parameters
        ----------
        first_histogram, second_histogram : array_like
            The amount at each point. The two totals must be equal.
        distance_matrix : array_like
            The cost of moving one unit from each point of the first histogram (rows) to
            each point of the second (columns).

        Returns
        -------
        float
            The least total cost of turning the first histogram into the second. It
            is 0 when both are all zeros.
        """
        first = np.ascontiguousarray(first_histogram, dtype=float)
        second = np.ascontiguousarray(second_histogram, dtype=float)
        # POT's network simplex normalizes by total mass and returns NaN (with a
        # divide-by-zero warning) when both signatures are empty; pyemd returned
        # 0, and the EMD between two zero-mass distributions is 0 by definition
        # (e.g. the CES-distance between two empty constellations).
        if not first.any() and not second.any():
            return 0.0
        # The native solver consumes C doubles, including for precomputed
        # ground metrics read from a machine of another byte order.
        distance_matrix = np.ascontiguousarray(distance_matrix, dtype=float)
        # ``ot.emd2`` returns the exact EMD *cost* (the unique optimal-transport
        # objective). ``check_marginals=False`` skips POT's mass-balance warning:
        # callers pass equal-mass distributions (normalized repertoires, or the
        # balanced phi signatures in ``ces.py``), and the check only warns -- it
        # does not affect the computed cost.
        return float(self.ot.emd2(first, second, distance_matrix, check_marginals=False))


# Usage
EMD = OptionalEMD()


class DistributionMeasureRegistry(Registry):
    """The registry for measures that compare two whole distributions.

    PyPhi's own registry is :data:`distribution_measures`. IIT 3.0 takes its measure
    for mechanisms from it (``config.formalism.iit.mechanism_phi_measure``).

    Examples
    --------
    >>> registry = DistributionMeasureRegistry()
    >>> @registry.register("MAX_DIFFERENCE")
    ... def max_difference(p, q):
    ...     return max(abs(a - b) for a, b in zip(p, q))
    >>> registry["MAX_DIFFERENCE"]([0.75, 0.25], [0.5, 0.5])
    0.25
    """

    # pylint: disable=arguments-differ

    desc = "distribution-to-distribution distance functions"

    def register(
        self,
        name: str,
        asymmetric: bool = False,
        supports_alphabet: Callable[[tuple[int, ...]], bool] = _any_alphabet,
    ) -> Callable[[Callable[..., float]], Callable[..., float]]:
        """Register the decorated function as a measure.

        The function takes two distributions ``p`` and ``q``, arrays of the same shape,
        and returns a ``float`` or :class:`DistanceResult`. If it also has an optional
        ``direction`` parameter, PyPhi passes the causal direction to it. See
        :mod:`pyphi.measures.distribution` for how to select it in the configuration.

        Parameters
        ----------
        name : str
            The name to register the measure under.
        asymmetric : bool, optional
            Whether the measure depends on the order of the two distributions. It is
            stored as the function's ``asymmetric`` attribute.
        supports_alphabet : callable, optional
            A function that takes the number of states of each unit, as a tuple, and
            returns whether the measure can be used for such units. By default the
            measure can be used for any.

        Returns
        -------
        callable
            The decorator, which returns the function itself.

        Raises
        ------
        TypeError
            From the decorator, if the function's required parameters are not
            exactly ``p`` and ``q``.
        """

        def register_func(func: Callable[..., float]) -> Callable[..., float]:
            if not satisfies_distribution_measure(func):
                raise TypeError(
                    f"Cannot register {func!r} as DistributionMeasure {name!r}: "
                    f"required params must be exactly (p, q); got "
                    f"{list(inspect.signature(func).parameters)}."
                )
            # Measure metadata is stored as attributes on the function object.
            func.name = name  # pyright: ignore[reportFunctionMemberAccess]
            func.asymmetric = asymmetric  # pyright: ignore[reportFunctionMemberAccess]
            func.supports_alphabet = supports_alphabet  # pyright: ignore[reportFunctionMemberAccess]
            self.store[name] = func
            return func

        return register_func


class StateAwareMeasureRegistry(Registry):
    """The registry for measures of one distribution at one of its states.

    PyPhi's own registry is :data:`state_aware_measures`. It holds
    ``INTRINSIC_DIFFERENTIATION`` (:func:`intrinsic_differentiation`), which is part of
    :func:`intrinsic_information`.
    """

    # pylint: disable=arguments-differ

    desc = "pointwise state-aware measures"

    def register(
        self,
        name: str,
        supports_alphabet: Callable[[tuple[int, ...]], bool] = _any_alphabet,
    ) -> Callable[[Callable[..., float]], Callable[..., float]]:
        """Register the decorated function as a measure.

        The function takes a distribution ``p`` and a ``state``, the index of an entry
        of the squeezed distribution, and returns a ``float`` or :class:`DistanceResult`.

        Parameters
        ----------
        name : str
            The name to register the measure under.
        supports_alphabet : callable, optional
            A function that takes the number of states of each unit, as a tuple, and
            returns whether the measure can be used for such units. By default the
            measure can be used for any.

        Returns
        -------
        callable
            The decorator, which returns the function itself.

        Raises
        ------
        TypeError
            From the decorator, if the function's required parameters are not
            exactly ``p`` and ``state``.
        """

        def register_func(func: Callable[..., float]) -> Callable[..., float]:
            if not satisfies_state_aware_measure(func):
                raise TypeError(
                    f"Cannot register {func!r} as StateAwareMeasure {name!r}: "
                    f"required params must be exactly (p, state); got "
                    f"{list(inspect.signature(func).parameters)}."
                )
            # Measure metadata is stored as attributes on the function object.
            func.name = name  # pyright: ignore[reportFunctionMemberAccess]
            func.supports_alphabet = supports_alphabet  # pyright: ignore[reportFunctionMemberAccess]
            self.store[name] = func
            return func

        return register_func


class CompositeMeasureRegistry(Registry):
    """The registry for the measures that define φ and intrinsic information in IIT 4.0.

    PyPhi's own registry is :data:`composite_measures`. The options
    ``mechanism_phi_measure``, ``system_phi_measure`` and ``specification_measure`` of
    ``config.formalism.iit`` take their values from it.
    """

    # pylint: disable=arguments-differ

    desc = "composite measures"

    def register(
        self,
        name: str,
        asymmetric: bool = False,
        applies_intrinsic_information_requirement: bool = False,
        partition_measure: Callable[..., Any] | None = None,
        supports_alphabet: Callable[[tuple[int, ...]], bool] = _any_alphabet,
    ) -> Callable[[Callable[..., Any]], Callable[..., Any]]:
        """Register the decorated function as a measure.

        PyPhi calls the function with the keyword arguments ``forward_repertoire``,
        ``partitioned_forward_repertoire`` and ``selectivity_repertoire``, so its first
        three parameters must have these names. They are arrays when every state is
        evaluated, and single probabilities when one state is. The function also takes
        an optional ``state``: when it is given, the function returns the value at that
        state as a :class:`DistanceResult`. See
        :func:`generalized_intrinsic_difference` for an example, and
        :mod:`pyphi.measures.distribution` for how to select a measure in the
        configuration.

        Parameters
        ----------
        name : str
            The name to register the measure under.
        asymmetric : bool, optional
            Whether the measure depends on which repertoire is the partitioned one.
            It is stored as the function's ``asymmetric`` attribute.
        applies_intrinsic_information_requirement : bool, optional
            Whether φₛ computed with this measure is limited by the intrinsic
            information of the system's specified state (Mayner et al. 2026,
            Eq. 23).
        partition_measure : callable, optional
            The composite measure that scores each partition when this measure is
            selected for the system. ``None`` uses this measure itself.
        supports_alphabet : callable, optional
            A function that takes the number of states of each unit, as a tuple, and
            returns whether the measure can be used for such units. By default the
            measure can be used for any.

        Returns
        -------
        callable
            The decorator, which returns the function itself.

        Raises
        ------
        TypeError
            From the decorator, if the names of the first three parameters do not
            contain ``forward``, ``partitioned`` and ``selectivity``, in that order.
        """

        def register_func(func: Callable[..., Any]) -> Callable[..., Any]:
            if not satisfies_composite_measure(func):
                raise TypeError(
                    f"Cannot register {func!r} as CompositeMeasure {name!r}: "
                    f"first three params must include 'forward', "
                    f"'partitioned', and 'selectivity'; got "
                    f"{list(inspect.signature(func).parameters)}."
                )
            # Measure metadata is stored as attributes on the function object.
            func.name = name  # pyright: ignore[reportFunctionMemberAccess]
            func.asymmetric = asymmetric  # pyright: ignore[reportFunctionMemberAccess]
            func.applies_intrinsic_information_requirement = (  # pyright: ignore[reportFunctionMemberAccess]
                applies_intrinsic_information_requirement
            )
            func.partition_measure = partition_measure  # pyright: ignore[reportFunctionMemberAccess]
            func.supports_alphabet = supports_alphabet  # pyright: ignore[reportFunctionMemberAccess]
            self.store[name] = func
            return func

        return register_func


class StatefulDistributionMeasureRegistry(Registry):
    """The registry for measures that compare two distributions at one state.

    PyPhi's own registry is :data:`stateful_distribution_measures`. No version of IIT
    accepts these measures in the configuration. They are for direct use.
    """

    # pylint: disable=arguments-differ

    desc = "two-distribution state-aware measures"

    def register(
        self,
        name: str,
        asymmetric: bool = False,
        supports_alphabet: Callable[[tuple[int, ...]], bool] = _any_alphabet,
    ) -> Callable[[Callable[..., float]], Callable[..., float]]:
        """Register the decorated function as a measure.

        The function takes two distributions ``p`` and ``q``, arrays of the same shape,
        and a ``state``, the index of an entry of the squeezed distributions. It returns
        a ``float`` or :class:`DistanceResult`.

        Parameters
        ----------
        name : str
            The name to register the measure under.
        asymmetric : bool, optional
            Whether the measure depends on the order of the two distributions. It is
            stored as the function's ``asymmetric`` attribute.
        supports_alphabet : callable, optional
            A function that takes the number of states of each unit, as a tuple, and
            returns whether the measure can be used for such units. By default the
            measure can be used for any.

        Returns
        -------
        callable
            The decorator, which returns the function itself.

        Raises
        ------
        TypeError
            From the decorator, if the function's required parameters are not
            exactly ``p``, ``q`` and ``state``.
        """

        def register_func(func: Callable[..., float]) -> Callable[..., float]:
            if not satisfies_stateful_distribution_measure(func):
                raise TypeError(
                    f"Cannot register {func!r} as StatefulDistributionMeasure "
                    f"{name!r}: required params must be exactly (p, q, state); "
                    f"got {list(inspect.signature(func).parameters)}."
                )
            # Measure metadata is stored as attributes on the function object.
            func.name = name  # pyright: ignore[reportFunctionMemberAccess]
            func.asymmetric = asymmetric  # pyright: ignore[reportFunctionMemberAccess]
            func.supports_alphabet = supports_alphabet  # pyright: ignore[reportFunctionMemberAccess]
            self.store[name] = func
            return func

        return register_func


distribution_measures = DistributionMeasureRegistry()
"""The registered measures that compare two whole distributions."""
state_aware_measures = StateAwareMeasureRegistry()
"""The registered measures of one distribution at one of its states."""
composite_measures = CompositeMeasureRegistry()
"""The registered measures for φ and intrinsic information in IIT 4.0."""
stateful_distribution_measures = StatefulDistributionMeasureRegistry()
"""The registered measures that compare two distributions at one state."""


class ActualCausationMeasureRegistry(Registry):
    """The registry for measures of causal strength in :mod:`pyphi.actual`.

    PyPhi's own registry is :data:`actual_causation_measures`. The option
    ``config.formalism.actual_causation.alpha_measure`` takes its value from it, but
    accepts only the measures that the selected version of actual causation defines:
    ``PMI`` and ``WPMI`` for ``AC_2019``. Other registered measures can be called
    directly.

    Examples
    --------
    >>> registry = ActualCausationMeasureRegistry()
    >>> @registry.register("DIFFERENCE")
    ... def difference(p, q):
    ...     return p - q
    >>> registry["DIFFERENCE"](0.75, 0.25)
    0.5
    """

    # pylint: disable=arguments-differ

    desc = "distance functions for use in actual causation calculations"

    def __init__(self) -> None:
        super().__init__()
        self._asymmetric: list[str] = []

    def register(
        self,
        name: str,
        asymmetric: bool = False,
        supports_alphabet: Callable[[tuple[int, ...]], bool] = _any_alphabet,
    ) -> Callable[[Callable[..., float]], Callable[..., float]]:
        """Register the decorated function as a measure.

        The function takes two probabilities to compare and returns a ``float``.

        Parameters
        ----------
        name : str
            The name to register the measure under.
        asymmetric : bool, optional
            Whether the measure depends on the order of the two probabilities.
            :meth:`asymmetric` lists the names of the measures that do.
        supports_alphabet : callable, optional
            A function that takes the number of states of each unit, as a tuple, and
            returns whether the measure can be used for such units. It is stored as
            the function's ``supports_alphabet`` attribute, and is not checked.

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
            # Measure metadata is stored as attributes on the function object.
            func.supports_alphabet = supports_alphabet  # pyright: ignore[reportFunctionMemberAccess]
            self.store[name] = func
            return func

        return register_func

    def asymmetric(self) -> list[str]:
        """Return the names of the measures that were registered as asymmetric."""
        return list(self._asymmetric)


actual_causation_measures = ActualCausationMeasureRegistry()
"""The registered measures of causal strength for actual causation."""


class np_suppress(np.errstate, ContextDecorator):
    """Ignore NumPy's warnings about division by zero and invalid operations.

    It can decorate a function or be used in a ``with`` statement. Use it only where
    these warnings are known not to point to a deeper problem.
    """

    def __init__(self) -> None:
        super().__init__(divide="ignore", invalid="ignore")


# Precomputed hamming matrices are loaded lazily on first use so IIT 4.0 runs
# and worker processes do not read 2.7 MB of IIT 3.0 tables at import time.
_NUM_PRECOMPUTED_HAMMING_MATRICES = 10


@functools.cache
def _precomputed_hamming_matrices() -> list[np.ndarray]:
    """Return the Hamming matrices for up to 9 binary units, from PyPhi's data files."""
    matrices = utils.load_data("hamming_matrices", _NUM_PRECOMPUTED_HAMMING_MATRICES)
    # Convert once per process, even on a big-endian host.
    return [np.ascontiguousarray(matrix, dtype=float) for matrix in matrices]


_cache_registry.register(
    _FunctoolsCacheAdapter(
        "measures.precomputed_hamming_matrices", _precomputed_hamming_matrices
    )
)


def _hamming_matrix(N: int) -> np.ndarray:
    """Return the Hamming distances between all states of ``N`` binary units.

    For units with more than two states, see :func:`_kary_hamming_matrix`.

    Parameters
    ----------
    N : int
        The number of units.

    Returns
    -------
    np.ndarray
        An array of shape ``(2**N, 2**N)`` whose entry ``[i, j]`` is the number
        of units that differ between states ``i`` and ``j``, in little-endian
        order.

    Examples
    --------
    >>> _hamming_matrix(2)
    array([[0., 1., 1., 2.],
           [1., 0., 2., 1.],
           [1., 2., 0., 1.],
           [2., 1., 1., 0.]])
    """
    if N < _NUM_PRECOMPUTED_HAMMING_MATRICES:
        return _precomputed_hamming_matrices()[N]
    return _compute_hamming_matrix(N)


@joblib_memory.cache
def _compute_hamming_matrix(N: int) -> np.ndarray:
    """Compute the matrix of :func:`_hamming_matrix`, or read it from the disk cache.

    :func:`_hamming_matrix` calls this for units without a precomputed matrix, that
    is, when ``N`` is at least ``_NUM_PRECOMPUTED_HAMMING_MATRICES``. The matrices are
    kept on disk because they are large and seldom needed: 8 MB for 10 units, and
    four times as much for each further unit.
    """
    if N == 0:
        return np.zeros((1, 1), dtype=float)
    from scipy.spatial.distance import cdist

    possible_states = (
        np.arange(1 << N, dtype=np.uint32)[:, None] >> np.arange(N, dtype=np.uint32)
    ) & 1
    return cdist(possible_states, possible_states, "hamming") * N


@joblib_memory.cache
def _kary_hamming_matrix(alphabet_sizes: tuple[int, ...]) -> np.ndarray:
    """Return the Hamming distances between the states of units that need not be binary.

    Entry ``[i, j]`` is the number of units that differ between states ``i`` and
    ``j``. States are in the little-endian order of
    :func:`~pyphi.distribution.flatten`, so the matrix matches a flattened
    repertoire.
    """
    if not alphabet_sizes:
        return np.zeros((1, 1), dtype=float)
    from scipy.spatial.distance import cdist

    states = (
        np.indices(alphabet_sizes, dtype=np.intp)
        .reshape(len(alphabet_sizes), -1, order="F")
        .T
    )
    return cdist(states, states, "hamming") * len(alphabet_sizes)


# In-memory k-ary ground metrics, mirroring the precomputed binary matrices:
# matrices for small state spaces are kept in memory (a filesystem-cache load
# per EMD call is ~500x slower than the binary path's dict lookup); larger
# ones stay in the joblib filesystem cache only. Bounded and registered so
# cache.info() / cache.clear_all() observe and release entries.
_MAX_IN_MEMORY_GROUND_METRIC_STATES = 2**_NUM_PRECOMPUTED_HAMMING_MATRICES


@functools.lru_cache(maxsize=64)
def _cached_kary_hamming_matrix(alphabet_sizes: tuple[int, ...]) -> np.ndarray:
    """Return the matrix of :func:`_kary_hamming_matrix`, kept in memory."""
    return _kary_hamming_matrix(alphabet_sizes)


_cache_registry.register(
    _FunctoolsCacheAdapter("measures.kary_hamming_matrices", _cached_kary_hamming_matrix)
)


def _ground_metric(alphabet_sizes: tuple[int, ...]) -> np.ndarray:
    """Return the Hamming distances between all states of the given units.

    Binary units use :func:`_hamming_matrix`. Other units use
    :func:`_kary_hamming_matrix`, kept in memory if there are fewer than
    ``_MAX_IN_MEMORY_GROUND_METRIC_STATES`` states.
    """
    if all(k == 2 for k in alphabet_sizes):
        return _hamming_matrix(len(alphabet_sizes))
    if math.prod(alphabet_sizes) < _MAX_IN_MEMORY_GROUND_METRIC_STATES:
        return _cached_kary_hamming_matrix(alphabet_sizes)
    return _kary_hamming_matrix(alphabet_sizes)


def hamming_emd(p: ArrayLike, q: ArrayLike) -> float:
    """Return the earth mover's distance between two distributions over states.

    This is the least total cost of turning one distribution into the other, when
    moving probability between two states costs the number of units that differ
    between them (their Hamming distance). It is a number of units, not of bits.

    Parameters
    ----------
    p, q : array_like
        The distributions, with one axis per unit. Axes of size 1 are ignored,
        and the other axes must have equal sizes. Units may have any number of
        states.

    Returns
    -------
    float
        The distance.

    Raises
    ------
    ValueError
        If the distributions are over different states.
    """
    p = np.asarray(p)
    q = np.asarray(q)
    alphabet_sizes: tuple[int, ...] = p.squeeze().shape
    q_alphabet_sizes: tuple[int, ...] = q.squeeze().shape
    if alphabet_sizes != q_alphabet_sizes:
        raise ValueError(
            "hamming_emd requires distributions of equal shape; got "
            f"{alphabet_sizes} and {q_alphabet_sizes}"
        )
    p_flat = flatten(p)
    q_flat = flatten(q)
    assert p_flat is not None
    assert q_flat is not None
    if np.array_equal(p_flat, q_flat):
        return 0.0
    if len(alphabet_sizes) <= 1:
        diff = p_flat - q_flat
        if abs(float(diff.sum())) <= 1e-12:
            # On a single unit (0-1 discrete metric), EMD equals total variation:
            # 1/2 * ||p - q||_1 (which reduces to |p[0] - q[0]| for binary).
            if p_flat.size == 2:
                return float(abs(diff[0]))
            return float(0.5 * np.abs(diff).sum())
    elif alphabet_sizes == (2, 2):
        diff = p_flat - q_flat
        if abs(float(diff.sum())) <= 1e-12:
            # Exact Kantorovich-Rubinstein dual on the 2-cube C_4 (little-endian
            # indices 0=00, 1=10, 2=01, 3=11; antipodal pairs (0, 3) and (1, 2)).
            return float(
                max(
                    0.5 * float(np.abs(diff).sum()),
                    abs(float(diff[0] - diff[3])),
                    abs(float(diff[1] - diff[2])),
                )
            )
    return EMD.compute(p_flat, q_flat, _ground_metric(alphabet_sizes))


def effect_emd(p: ArrayLike, q: ArrayLike) -> float:
    """Return the earth mover's distance between two effect repertoires.

    In an effect repertoire the units are independent, so the distance is the sum of
    one distance per unit: half of the summed absolute differences between the
    probabilities of the unit's states. The result equals :func:`hamming_emd` for
    such distributions only.

    Parameters
    ----------
    p, q : array_like
        The effect repertoires, with one axis per unit and equal shapes.

    Returns
    -------
    float
        The distance.

    Raises
    ------
    ValueError
        If the shapes differ.
    """
    p = np.asarray(p)
    q = np.asarray(q)
    if p.shape != q.shape:
        raise ValueError(
            "effect_emd requires distributions of equal shape; got "
            f"{p.shape} and {q.shape}"
        )
    total = 0.0
    for i in range(p.ndim):
        size = p.shape[i]
        if size == 1:
            continue
        if size == 2:
            total += abs(marginal_zero(p, i) - marginal_zero(q, i))
        else:
            # Total variation = 1/2 * L1 between the node's k-ary marginals.
            total += 0.5 * np.abs(marginal(p, i) - marginal(q, i)).sum()
    return float(total)


@distribution_measures.register("EMD")
def emd(p: ArrayLike, q: ArrayLike, direction: Direction | None = None) -> float:
    """Return the earth mover's distance (EMD) between two repertoires.

    This is IIT 3.0's default measure of the difference between a repertoire and its
    partitioned form. It is the least total cost of turning one distribution into the
    other, when moving probability between two states costs the number of units that
    differ between them.

    Parameters
    ----------
    p, q : array_like
        The repertoires, with one axis per unit and equal shapes.
    direction : Direction, optional
        With ``EFFECT``, the faster :func:`effect_emd` is used, which is correct
        only for effect repertoires. With ``CAUSE`` or ``None``,
        :func:`hamming_emd` is used.

    Returns
    -------
    DistanceResult
        The distance, as a number of units. It is not rounded.

    Raises
    ------
    ValueError
        If ``direction`` is anything else, or the shapes differ.
    """
    if (direction == Direction.CAUSE) or (direction is None):
        func = hamming_emd
    elif direction == Direction.EFFECT:
        func = effect_emd
    else:
        validate.direction(direction)
        raise ValueError(f"Invalid direction: {direction}")

    return DistanceResult(func(p, q), method="EMD", direction=direction)


@distribution_measures.register("L1")
def l1(p: ArrayLike, q: ArrayLike) -> float:
    """Return the L1 distance between two distributions, ``Σᵢ |pᵢ − qᵢ|``.

    Parameters
    ----------
    p, q : array_like
        The distributions, of equal shape.

    Returns
    -------
    DistanceResult
        The distance, between 0 and 2. It is a sum of probabilities and has no
        unit.
    """
    p = np.asarray(p)
    q = np.asarray(q)
    return DistanceResult(np.abs(p - q).sum(), method="L1")


@distribution_measures.register("ENTROPY_DIFFERENCE")
def entropy_difference(p: ArrayLike, q: ArrayLike) -> float:
    """Return the absolute difference of the entropies of two distributions, in bits.

    This is ``|H(p) − H(q)|``, where ``H(p) = −Σᵢ pᵢ log₂ pᵢ``.

    Parameters
    ----------
    p, q : array_like
        The distributions.

    Returns
    -------
    DistanceResult
        The difference.
    """
    from scipy.special import entr

    hp = entr(p).sum() / _LN_OF_2
    hq = entr(q).sum() / _LN_OF_2
    return DistanceResult(abs(hp - hq), method="ENTROPY_DIFFERENCE")


@distribution_measures.register("PSQ2")
def psq2(p: ArrayLike, q: ArrayLike) -> float:
    r"""Return the PSQ2 difference between two distributions.

    It is :math:`\lvert f(p) - f(q) \rvert`, where

    .. math::
        f(x) = \sum_{i=1}^{N} x_i^2 \log_2 (N x_i)

    and :math:`N` is the number of states.

    Parameters
    ----------
    p, q : array_like
        The distributions.

    Returns
    -------
    DistanceResult
        The difference.
    """
    from scipy.special import entr

    p = np.asarray(p)
    q = np.asarray(q)
    fp = (p * (-1.0 * entr(p))).sum() / _LN_OF_2 + (p**2 * log2(p.size)).sum()
    fq = (q * (-1.0 * entr(q))).sum() / _LN_OF_2 + (q**2 * log2(q.size)).sum()
    return DistanceResult(abs(fp - fq), method="PSQ2")


@distribution_measures.register("MP2Q", asymmetric=True)
@np_suppress()
def mp2q(p: ArrayLike, q: ArrayLike) -> float:
    r"""Return the MP2Q difference between two distributions.

    It is

    .. math::
        \frac{1}{N}
        \sum_{i=1}^{N} \frac{p_i^2}{q_i} \log_2\left(\frac{p_i}{q_i}\right)

    where :math:`N` is the number of states.

    Parameters
    ----------
    p, q : array_like
        The distributions, of equal shape.

    Returns
    -------
    DistanceResult
        The difference. States with pᵢ = 0 contribute 0, and a state with
        pᵢ > 0 and qᵢ = 0 makes it infinite.
    """
    p = np.asarray(p, dtype=float)
    q = np.asarray(q, dtype=float)
    # There is already a factor of p in the `information_density`, so we only
    # multiply by p, not p**2. Terms with p_i = 0 contribute nothing (the
    # p_i^2 factor dominates the 1/q_i pole), so they are masked to zero
    # rather than left as 0/0 = NaN; p_i > 0 with q_i = 0 stays +inf.
    density = information_density(p, q)
    ratio = np.divide(p, q, out=np.zeros_like(p), where=p > 0)
    terms = np.where(p > 0, ratio * density, 0.0)
    return DistanceResult(
        np.sum(terms / p.size),
        method="MP2Q",
        asymmetric=True,
    )


def information_density(p: ArrayLike, q: ArrayLike) -> np.ndarray:
    """Return the elementwise information density pᵢ log₂(pᵢ / qᵢ) of two distributions.

    This is also called the elementwise relative entropy (see
    :obj:`scipy.special.rel_entr`). It is measured in ibits.

    Parameters
    ----------
    p, q : array_like
        The distributions, of equal shape.

    Returns
    -------
    numpy.ndarray
        One value per state: 0 where pᵢ = 0, and ``+inf`` where pᵢ > 0 and
        qᵢ = 0.

    Notes
    -----
    Where both probabilities are positive the value is finite, even when the
    quotient pᵢ / qᵢ is too large or too small for a float. Those entries are
    computed from the binary exponents of pᵢ and qᵢ.
    """
    from scipy.special import rel_entr

    density = rel_entr(p, q) / _LN_OF_2
    if not np.all(np.isfinite(density)):
        p_array = np.asarray(p, dtype=float)
        q_array = np.asarray(q, dtype=float)
        # Both probabilities positive and finite, so the density is finite:
        # the quotient formed inside ``rel_entr`` overflowed or underflowed.
        out_of_range = (
            ~np.isfinite(density)
            & (p_array > 0)
            & (q_array > 0)
            & np.isfinite(p_array)
            & np.isfinite(q_array)
        )
        if np.any(out_of_range):
            with np.errstate(divide="ignore", invalid="ignore"):
                exact = p_array * _log2_ratio_by_exponent(p_array, q_array)
            density = np.where(out_of_range, exact, density)
    return density


@distribution_measures.register("KLD", asymmetric=True)
def kld(p: ArrayLike, q: ArrayLike) -> float:
    """Return the Kullback-Leibler divergence of ``p`` from ``q``, in bits.

    This is Σᵢ pᵢ log₂(pᵢ / qᵢ).

    Parameters
    ----------
    p, q : array_like
        The distributions, of equal shape.

    Returns
    -------
    DistanceResult
        The divergence. It is infinite if a state has pᵢ > 0 and qᵢ = 0.
    """
    return DistanceResult(information_density(p, q).sum(), method="KLD", asymmetric=True)


def absolute_information_density(p: ArrayLike, q: ArrayLike) -> np.ndarray:
    """Return each state's absolute information density, ``|pᵢ log₂(pᵢ / qᵢ)|``.

    See :func:`information_density`.

    Parameters
    ----------
    p, q : array_like
        The distributions, of equal shape.

    Returns
    -------
    numpy.ndarray
        One value per state, in ibits.
    """
    return np.abs(information_density(p, q))


def approximate_specified_state(
    repertoire: ArrayLike, partitioned_repertoire: ArrayLike
) -> np.ndarray:
    r"""Return an estimate of the purview state at which two repertoires differ the most.

    The exact state is the one that maximizes p log₂(p / q), the quantity whose maximum
    is the :func:`intrinsic_difference`. Finding it means comparing every state. This
    function instead chooses each unit's state in turn, which takes a time
    proportional to the number of units. The result is often the exact state, but not
    always.

    Parameters
    ----------
    repertoire : array_like
        The repertoire p, with one axis per unit. The units must be binary, and
        independent of each other.
    partitioned_repertoire : array_like
        The repertoire q under a partition, of the same shape.

    Returns
    -------
    numpy.ndarray
        An array of shape ``(1, n)`` with the state of each of the ``n`` units
        whose axes have more than one state.

    Notes
    -----
    Each unit is described by its own probability distributions. If one of a unit's
    states has a probability of at least 1/2 that the partition does not increase,
    that state is chosen, and the first of them if both do.

    The other units are then added one at a time. Suppose that the states chosen so
    far have the joint probabilities :math:`p_k` and :math:`q_k`. In the next unit,
    let :math:`p_z` and :math:`q_z` be the probabilities of the state that the
    partition makes less probable, where :math:`p_z < 1/2`. The unit's other state gives
    the larger value if

    .. math::
        \log_2 \left( \frac{p_k}{q_k} \right) > \frac{1}{1-2p_z} \left(
        p_z \log_2 \left( \frac{p_z}{q_z} \right) - (1-p_z)
        \log_2 \left( \frac{1-p_z}{1-q_z} \right) \right)

    The left-hand side depends on the states already chosen. The units are added in
    ascending order of the right-hand side.
    """

    def joint_to_marginals(rep: np.ndarray) -> np.ndarray:
        """Return the distribution of each unit in a repertoire, one row per unit."""
        rep = np.asarray(rep, dtype=float).squeeze()
        if rep.ndim == 1:
            return rep.reshape(1, -1)
        axes = tuple(range(rep.ndim))
        return np.vstack([rep.sum(axes[:n] + axes[n + 1 :]) for n in axes])

    with np.errstate(divide="ignore", invalid="ignore"):
        P = joint_to_marginals(np.asarray(repertoire))
        Q = joint_to_marginals(np.asarray(partitioned_repertoire))

        purview_size = P.shape[0]
        specified_states = np.empty(purview_size, dtype=int)

        # Find "fixed" nodes: those whose most selective state (p >= 1/2) is
        # also informative (p >= q, up to numerical tolerance for equal marginals).
        is_selective = P >= 0.5
        informativeness = np.where((P == 0.0) & (Q == 0.0), 0.0, P / Q)
        is_informative = (informativeness >= 1.0) | numerics.eq_mask(
            informativeness, 1.0
        )
        fixed_mask = np.any(is_selective & is_informative, axis=1)
        fixed_nodes = np.flatnonzero(fixed_mask)

        # Lowest index wins ties, matching the documented tie-break rule.
        inf_states = np.argmax(informativeness, axis=1)

        tmp_inform = 0.0
        for fixed_node in fixed_nodes:
            # Tied states (e.g. P == Q == [0.5, 0.5]): lowest index wins.
            state = int(
                np.flatnonzero(is_selective[fixed_node] & is_informative[fixed_node])[0]
            )
            specified_states[fixed_node] = state
            tmp_inform += float(np.log2(P[fixed_node, state] / Q[fixed_node, state]))

        if fixed_nodes.size == purview_size:
            return specified_states.reshape(1, -1)

        # Estimate the state of remaining (non-fixed) nodes greedily by their
        # discriminant, updating temporary informativeness incrementally.
        nonfixed_nodes = np.flatnonzero(~fixed_mask)
        nonfixed_inf = inf_states[nonfixed_nodes]
        p = P[nonfixed_nodes, nonfixed_inf]
        q = Q[nonfixed_nodes, nonfixed_inf]
        discriminants = (p * np.log2(p / q) - (1 - p) * np.log2((1 - p) / (1 - q))) / (
            1 - 2 * p
        )

        # Smaller discriminant -> more likely the true specified state violates
        # p > q, so consider non-fixed nodes in ascending discriminant order.
        for index in np.argsort(discriminants):
            discriminant = float(discriminants[index])
            nonfixed_node = nonfixed_nodes[index]
            inf_state = int(inf_states[nonfixed_node])

            # Binary units only: the alternative to a node's informative state is
            # its complement. Exact comparison is intended: this is a documented
            # approximation, so a sub-precision tie degrades an explicit guess,
            # not an exact result.
            if discriminant < tmp_inform:
                state = 1 - inf_state
            else:
                state = inf_state

            specified_states[nonfixed_node] = state
            tmp_inform += float(
                np.log2(P[nonfixed_node, state] / Q[nonfixed_node, state])
            )

    return specified_states.reshape(1, -1)


@distribution_measures.register("ID", asymmetric=True)
def intrinsic_difference(p: ArrayLike, q: ArrayLike) -> float:
    """Return the intrinsic difference (ID) between two distributions, in ibits.

    This is maxᵢ pᵢ log₂(pᵢ / qᵢ), the largest contribution of any one state to the
    Kullback-Leibler divergence (Mayner et al. 2026, Eq. 3) [1]_.

    Parameters
    ----------
    p, q : array_like
        The distributions, of equal shape.

    Returns
    -------
    DistanceResult
        The difference. It is infinite if a state has pᵢ > 0 and qᵢ = 0.

    References
    ----------
    .. [1] Barbosa LS, Marshall W, Streipert S, Albantakis L, Tononi G (2020).
       A measure for intrinsic information. *Sci Rep* 10, 18803.
       https://doi.org/10.1038/s41598-020-75943-4
    """
    return DistanceResult(
        np.max(information_density(p, q)), method="ID", asymmetric=True
    )


@distribution_measures.register("AID", asymmetric=True)
@distribution_measures.register("KLM", asymmetric=True)  # Backwards-compatible alias
@distribution_measures.register("BLD", asymmetric=True)  # Backwards-compatible alias
def absolute_intrinsic_difference(p: ArrayLike, q: ArrayLike) -> float:
    """Return the absolute intrinsic difference (AID) of two distributions, in ibits.

    This is ``maxᵢ |pᵢ log₂(pᵢ / qᵢ)|``, the :func:`intrinsic_difference` with the
    absolute value taken before the maximum. ``KLM`` and ``BLD`` are other registered
    names for it.

    Parameters
    ----------
    p, q : array_like
        The distributions, of equal shape.

    Returns
    -------
    DistanceResult
        The difference. It is infinite if a state has pᵢ > 0 and qᵢ = 0.
    """
    return DistanceResult(
        np.max(absolute_information_density(p, q)), method="AID", asymmetric=True
    )


@stateful_distribution_measures.register("IIT_4.0_SMALL_PHI", asymmetric=True)
def iit_4_small_phi(p: ArrayLike, q: ArrayLike, state: State) -> float:
    """Return the absolute information density ``|p log₂(p / q)|`` of a state, in ibits.

    Despite its name, no version of IIT 4.0 in PyPhi uses this measure for φ: see
    :func:`generalized_intrinsic_difference`.

    Parameters
    ----------
    p, q : array_like
        The distributions, of equal shape.
    state : int or tuple of int
        The state, as an index into the distributions without their axes of
        size 1.

    Returns
    -------
    DistanceResult
        The value at ``state``.
    """
    return DistanceResult(
        absolute_information_density(p, q).squeeze()[state],
        method="IIT_4.0_SMALL_PHI",
        asymmetric=True,
        state=state,
    )


@stateful_distribution_measures.register(
    "IIT_4.0_SMALL_PHI_NO_ABSOLUTE_VALUE", asymmetric=True
)
def iit_4_small_phi_no_absolute_value(p: ArrayLike, q: ArrayLike, state: State) -> float:
    """Return the information density p log₂(p / q) at one state, in ibits.

    This is :func:`iit_4_small_phi` without the absolute value, so it is negative where
    p < q.

    Parameters
    ----------
    p, q : array_like
        The distributions, of equal shape.
    state : int or tuple of int
        The state, as an index into the distributions without their axes of
        size 1.

    Returns
    -------
    DistanceResult
        The value at ``state``.
    """
    return DistanceResult(
        information_density(p, q).squeeze()[state],
        method="IIT_4.0_SMALL_PHI_NO_ABSOLUTE_VALUE",
        asymmetric=True,
        state=state,
    )


@composite_measures.register("GENERALIZED_INTRINSIC_DIFFERENCE", asymmetric=True)
@composite_measures.register("INTRINSIC_SPECIFICATION", asymmetric=True)
def generalized_intrinsic_difference(
    forward_repertoire: ArrayLike,
    partitioned_forward_repertoire: ArrayLike,
    selectivity_repertoire: ArrayLike,
    state: State | None = None,
) -> Repertoire | float:
    r"""Return the generalized intrinsic difference (GID) of two repertoires, in ibits.

    For each state it is

    .. math::
        s \, \log_2 \left( \frac{f}{f^{\theta}} \right)

    where :math:`f` is the forward probability, :math:`f^{\theta}` the same probability
    under a partition, and :math:`s` the selectivity: the probability of the state in
    the cause or effect repertoire. For effects, :math:`s = f`.

    This is the measure of φ in IIT 4.0, for mechanisms and for systems, before taking
    the positive part (Albantakis et al. 2023, Eqs. 19, 20, 41 and 44). With the
    unconstrained probability in place of the partitioned one, it is the intrinsic
    information of the state (Eqs. 5, 7, 34 and 35). It is registered under the names
    ``GENERALIZED_INTRINSIC_DIFFERENCE`` and ``INTRINSIC_SPECIFICATION``.

    Parameters
    ----------
    forward_repertoire : array_like
        The forward probabilities, or one of them.
    partitioned_forward_repertoire : array_like
        The forward probabilities under the partition.
    selectivity_repertoire : array_like
        The probabilities of the states in the cause or effect repertoire.
    state : tuple of int, optional
        The index of the state to evaluate. ``None`` evaluates every state.

    Returns
    -------
    numpy.ndarray or DistanceResult
        The value of each state, or the value at ``state`` if it is given. A value
        is negative where the partition increases the probability, and 0 where
        either forward probability is 0.
    """
    selectivity_repertoire = np.asarray(selectivity_repertoire)
    informativeness = pointwise_mutual_information_vector(
        forward_repertoire, partitioned_forward_repertoire
    )
    gid = selectivity_repertoire * informativeness
    if state is None:
        return gid
    return DistanceResult(
        gid[state],
        method="GENERALIZED_INTRINSIC_DIFFERENCE",
        asymmetric=True,
        state=state,
    )


intrinsic_specification = generalized_intrinsic_difference  # alias


def pointwise_intrinsic_differentiation(p):
    """Return each state's intrinsic differentiation −log₂ pᵢ, in ibits.

    Parameters
    ----------
    p : array_like
        The distribution.

    Returns
    -------
    numpy.ndarray
        One value per state. It is 0, not infinite, where pᵢ = 0.
    """
    p = np.asarray(p, dtype=float)
    out = np.zeros_like(p)
    return -np.log2(p, out=out, where=(p > 0))


@state_aware_measures.register("INTRINSIC_DIFFERENTIATION")
def intrinsic_differentiation(p, state):
    """Return the intrinsic differentiation −log₂ p of one state, in ibits.

    It is 0 when the state is certain, and grows as the state becomes less probable
    (Mayner et al. 2026, Eqs. 4 and 6).

    Parameters
    ----------
    p : numpy.ndarray
        The distribution.
    state : int or tuple of int, optional
        The state, as an index into the distribution without its axes of size 1.
        ``None`` considers every state.

    Returns
    -------
    DistanceResult
        The value at ``state``. If several states are considered, it is the
        smallest value that is positive to within ``config.numerics.precision``,
        or 0 if there is none.
    """
    p = p.squeeze()
    if state is not None:
        p = p[state]
    surprisal = pointwise_intrinsic_differentiation(p)
    positive_entries = surprisal[numerics.positive_mask(surprisal)]
    return DistanceResult(
        np.min(positive_entries) if positive_entries.size > 0 else 0.0,
        method="INTRINSIC_DIFFERENTIATION",
        asymmetric=False,
        state=state,
    )


@composite_measures.register(
    "INTRINSIC_INFORMATION",
    asymmetric=True,
    applies_intrinsic_information_requirement=True,
    partition_measure=generalized_intrinsic_difference,
)
def intrinsic_information(
    forward_repertoire,
    partitioned_forward_repertoire,
    selectivity_repertoire,
    state=None,
):
    r"""Return a state's intrinsic information, limited by its differentiation, in ibits.

    It is the lesser of the state's intrinsic specification
    (:func:`generalized_intrinsic_difference`) and its intrinsic differentiation
    (:func:`intrinsic_differentiation`), as defined by Mayner et al. (2026):

    .. math::
        \text{ii}(s) = \min\bigl(\text{specification}(s),
        \text{differentiation}(s)\bigr)

    When it is selected for the system
    (``config.formalism.iit.system_phi_measure = "INTRINSIC_INFORMATION"``), partitions
    are still scored with the generalized intrinsic difference, and φₛ cannot exceed
    the intrinsic information of the system's specified state (Eq. 23 in that paper).

    Parameters
    ----------
    forward_repertoire : array_like
        The forward probabilities, or one of them.
    partitioned_forward_repertoire : array_like
        The forward probabilities under the partition, or the unconstrained ones.
    selectivity_repertoire : array_like
        The probabilities of the states in the cause or effect repertoire. The
        differentiation is also computed from these.
    state : tuple of int, optional
        The index of the state to evaluate. ``None`` evaluates every state.

    Returns
    -------
    numpy.ndarray or DistanceResult
        The value of each state, or the value at ``state`` if it is given. In that
        case the result's ``specification`` and ``differentiation`` attributes hold
        the two quantities.
    """
    specification = generalized_intrinsic_difference(
        forward_repertoire,
        partitioned_forward_repertoire,
        selectivity_repertoire,
        state=state,
    )
    # The differentiation operand is the cause/effect repertoire
    # (``selectivity_repertoire``): on the cause side that is the Bayes
    # posterior of Mayner et al. 2026, Eq. 11 — the distribution Eqs. 4 and 6
    # define i_diff over — while on the effect side it coincides with the
    # forward repertoire. The forward repertoire itself is unnormalized on
    # the cause side and would overstate the surprisal by -log2 of its
    # normalizer.
    if state is None:
        # Per-state i_diff vector, kept at the repertoire's canonical rank so
        # the elementwise minimum with the specification array aligns axis by
        # axis (a squeezed operand would broadcast against the singleton axes
        # of non-purview nodes, yielding wrong values and wrong-rank states).
        # Entries with p = 0 carry surprisal 0.0; they cannot win a
        # downstream argmax because the specification term vanishes at zero
        # forward probability as well.
        differentiation = pointwise_intrinsic_differentiation(
            np.asarray(selectivity_repertoire, dtype=float)
        )
    else:
        differentiation = intrinsic_differentiation(selectivity_repertoire, state=state)
    # Assumes single value at this point; state selection delegated to sub-functions.
    if not np.isscalar(specification) or not np.isscalar(differentiation):
        return np.minimum(specification, differentiation)
    # Single value
    return DistanceResult(
        min(specification, differentiation),  # pyright: ignore[reportArgumentType]
        method="INTRINSIC_INFORMATION",
        asymmetric=True,
        state=state,
        specification=specification,
        differentiation=differentiation,
    )


@stateful_distribution_measures.register("APMI", asymmetric=True)
def absolute_pointwise_mutual_information(
    p: ArrayLike, q: ArrayLike, state: int | tuple[int, ...]
) -> float:
    """Return the absolute pointwise mutual information ``|log₂(p / q)|``, in bits.

    No version of IIT in PyPhi uses this measure.

    Parameters
    ----------
    p, q : array_like
        The distributions, of equal shape.
    state : int or tuple of int
        The state, as an index into the distributions without their axes of
        size 1.

    Returns
    -------
    float
        The value at ``state``. It is infinite if exactly one of the
        probabilities is 0, and 0 if both are.
    """
    p_i = float(np.asarray(p, dtype=float).squeeze()[state])
    q_i = float(np.asarray(q, dtype=float).squeeze()[state])
    if p_i == 0.0 and q_i == 0.0:
        return 0.0
    if p_i == 0.0 or q_i == 0.0:
        return inf
    return abs(_scalar_log2_ratio(p_i, q_i))


def _scalar_log2_ratio(p: float, q: float) -> float:
    """Return log₂(p / q), which is finite if both are positive and finite.

    Where ``0.5 < p / q < 2.0`` (equivalently ``0.5·q < p < 2·q`` in exact
    arithmetic), evaluates ``log1p((p - q) / q) / ln(2)``: Sterbenz's lemma
    makes ``p - q`` exact and avoids the relative precision loss of
    ``log2(p / q)`` near unity. Outside that band, uses ``log2(p / q)``
    while the quotient is a normal float, and falls back to binary
    exponents (see :func:`_log2_ratio_by_exponent`) when it overflows,
    underflows, or is subnormal.
    """
    if p == q and 0.0 < p < inf:
        return 0.0
    ratio = p / q
    if 0.5 < ratio < 2.0:
        return log1p((p - q) / q) / _LN_OF_2
    if _SMALLEST_NORMAL <= ratio < inf:
        return log2(ratio)
    if p > 0.0 and q > 0.0 and p < inf and q < inf:
        mantissa_p, exponent_p = frexp(p)
        mantissa_q, exponent_q = frexp(q)
        return log2(mantissa_p / mantissa_q) + (exponent_p - exponent_q)
    # A negative or non-finite argument: not a probability.
    return log2(ratio)


def pointwise_mutual_information_vector(p: ArrayLike, q: ArrayLike) -> np.ndarray:
    """Return the pointwise mutual information log₂(pᵢ / qᵢ) of each state, in bits.

    Parameters
    ----------
    p, q : array_like
        The distributions, of equal shape.

    Returns
    -------
    numpy.ndarray
        One value per state. It is 0 where either probability is 0, and finite
        for every pair of positive probabilities.

    Notes
    -----
    Where ``0.5 < p / q < 2.0`` and ``p != q``, the value is computed as
    ``log1p((p - q) / q) / ln(2)``. The difference ``p - q`` is then exact (Sterbenz's
    lemma), which keeps full relative accuracy near 1. Elsewhere it is ``log2(p / q)``,
    or is computed from the binary exponents of ``p`` and ``q`` when the quotient is
    too large or too small for a float.
    """
    p = np.asarray(p, dtype=float)
    q = np.asarray(q, dtype=float)
    with np.errstate(divide="ignore", invalid="ignore", over="ignore", under="ignore"):
        ratio = p / q
        pmi = np.log2(ratio)
        near_one = (ratio > 0.5) & (ratio < 2.0) & (p != q)
        if np.any(near_one):
            if pmi.ndim == 0:
                pmi = np.asarray(log1p(float(p - q) / float(q)) / _LN_OF_2, dtype=float)
            else:
                p_near = p if p.ndim == 0 else np.broadcast_to(p, ratio.shape)[near_one]
                q_near = q if q.ndim == 0 else np.broadcast_to(q, ratio.shape)[near_one]
                pmi[near_one] = np.log1p((p_near - q_near) / q_near) / _LN_OF_2
        # The logarithm of a normal positive quotient lies in [-1022, 1024).
        # Every entry inside ±1022 is therefore already final, which is the
        # case for all but extreme inputs and needs no further pass.
        settled = np.abs(pmi) <= _LOG2_NORMAL_BOUND
        if np.all(settled):
            return pmi
        # Two positive finite probabilities whose quotient overflowed,
        # underflowed or is subnormal: the logarithm itself is finite.
        out_of_range = ~settled & (p > 0) & (q > 0) & (p < inf) & (q < inf)
        if np.any(out_of_range):
            pmi = np.where(out_of_range, _log2_ratio_by_exponent(p, q), pmi)
    return np.nan_to_num(pmi, nan=0.0, posinf=0.0, neginf=0.0)


@actual_causation_measures.register("PMI", asymmetric=True)
def pointwise_mutual_information(p: float, q: float) -> float:
    """Return the pointwise mutual information (PMI) log₂(p / q), in bits.

    This is the default measure of causal strength for actual causation.

    Parameters
    ----------
    p : float
        The first probability.
    q : float
        The second probability.

    Returns
    -------
    float
        The value. It is 0 if either probability is exactly 0, and finite
        otherwise, even when the quotient ``p / q`` is too large or too small for
        a float.
    """
    # Exact comparison is intended: probabilities from the transition plumbing
    # are exactly 0 or bounded away from 0; see
    # test/measures/test_precision_confirmations.py
    if p == 0.0 or q == 0.0:
        return 0.0
    return _scalar_log2_ratio(float(p), float(q))


@actual_causation_measures.register("WPMI", asymmetric=True)
def weighted_pointwise_mutual_information(p: float, q: float) -> float:
    """Return the weighted pointwise mutual information (WPMI) p log₂(p / q), in ibits.

    Parameters
    ----------
    p : float
        The first probability, which is also the weight.
    q : float
        The second probability.

    Returns
    -------
    float
        The value. It is 0 if either probability is exactly 0.
    """
    return p * pointwise_mutual_information(p, q)


# ---------------------------------------------------------------------------
# Resolver helpers: name -> typed measure callable
# ---------------------------------------------------------------------------


def resolve_mechanism_measure(
    name: str,
    alphabet_sizes: tuple[int, ...] | None = None,
) -> (
    DistributionMeasure
    | StateAwareMeasure
    | StatefulDistributionMeasure
    | CompositeMeasure
):
    """Return the measure registered under a name in any of the registries for IIT.

    Parameters
    ----------
    name : str
        The name of a measure in :data:`distribution_measures`,
        :data:`state_aware_measures`, :data:`stateful_distribution_measures` or
        :data:`composite_measures`.
    alphabet_sizes : tuple of int, optional
        The number of states of each unit. If given, the measure must support
        such units.

    Returns
    -------
    callable
        The measure.

    Raises
    ------
    ValueError
        If no measure has that name.
    NotImplementedError
        If the measure does not support units with these numbers of states.
    """
    from typing import cast

    if name in distribution_measures:
        measure = cast(DistributionMeasure, distribution_measures[name])
    elif name in state_aware_measures:
        measure = cast(StateAwareMeasure, state_aware_measures[name])
    elif name in stateful_distribution_measures:
        measure = cast(StatefulDistributionMeasure, stateful_distribution_measures[name])
    elif name in composite_measures:
        measure = cast(CompositeMeasure, composite_measures[name])
    else:
        available = sorted(
            set(distribution_measures)
            | set(state_aware_measures)
            | set(stateful_distribution_measures)
            | set(composite_measures)
        )
        raise ValueError(f"Unknown mechanism measure {name!r}. Available: {available}")
    if alphabet_sizes is not None:
        supports = getattr(measure, "supports_alphabet", None)
        if supports is not None and not supports(alphabet_sizes):
            raise NotImplementedError(
                f"Measure {name!r} does not support alphabet sizes "
                f"{alphabet_sizes}. "
                f"For multi-valued substrates, use an alphabet-generic "
                f"measure (AID, GID, INTRINSIC_INFORMATION, "
                f"GENERALIZED_INTRINSIC_DIFFERENCE). "
                f"See Gomez et al. 2021 §2.3 "
                f"(https://doi.org/10.3390/e23010006) for the theoretical "
                f"rationale."
            )
    return measure


def resolve_system_measure(name: str) -> CompositeMeasure:
    """Return the measure for φₛ that is registered under a name.

    Parameters
    ----------
    name : str
        The name of a measure in :data:`composite_measures`.

    Returns
    -------
    callable
        The measure.

    Raises
    ------
    ValueError
        If no composite measure has that name.
    """
    from typing import cast

    if name in composite_measures:
        return cast(CompositeMeasure, composite_measures[name])
    raise ValueError(
        f"Unknown system measure {name!r}. Available: {sorted(composite_measures)}"
    )


def resolve_distribution_measure(name: str) -> DistributionMeasure:
    """Return the measure between two distributions that is registered under a name.

    Parameters
    ----------
    name : str
        The name of a measure in :data:`distribution_measures`.

    Returns
    -------
    callable
        The measure.

    Raises
    ------
    ValueError
        If no distribution measure has that name.
    """
    from typing import cast

    if name in distribution_measures:
        return cast(DistributionMeasure, distribution_measures[name])
    raise ValueError(
        f"Unknown distribution measure {name!r}. "
        f"Available: {sorted(distribution_measures)}"
    )


def resolve_actual_causation_measure(name: str) -> DistributionMeasure:
    """Return the measure for actual causation that is registered under a name.

    Parameters
    ----------
    name : str
        The name of a measure in :data:`actual_causation_measures`.

    Returns
    -------
    callable
        The measure.

    Raises
    ------
    ValueError
        If no actual causation measure has that name.
    """
    from typing import cast

    if name in actual_causation_measures:
        return cast(DistributionMeasure, actual_causation_measures[name])
    raise ValueError(
        f"Unknown actual-causation measure {name!r}. "
        f"Available: {sorted(actual_causation_measures)}"
    )


@functools.cache
def _distribution_measure_params(
    func: Callable[..., object],
) -> tuple[frozenset[str], bool]:
    """Return a distribution measure's parameter names, and if one is ``direction``."""
    params = frozenset(inspect.signature(func).parameters)
    return params, "direction" in params


_cache_registry.register(
    _FunctoolsCacheAdapter(
        "measures.distribution_measure_params", _distribution_measure_params
    )
)


def repertoire_distance(
    r1: ArrayLike,
    r2: ArrayLike,
    direction: Direction | None = None,
    repertoire_distance: (
        DistributionMeasure
        | StateAwareMeasure
        | StatefulDistributionMeasure
        | CompositeMeasure
        | None
    ) = None,
    **kwargs,
) -> float:
    """Return the difference between two repertoires according to a given measure.

    Parameters
    ----------
    r1, r2 : array_like
        The repertoires, of equal shape.
    direction : Direction, optional
        The causal direction, ``CAUSE`` or ``EFFECT``. It is passed to measures
        that take one, such as :func:`emd`.
    repertoire_distance : callable
        The measure itself, not its name: a function from
        :data:`distribution_measures` or :data:`stateful_distribution_measures`.
    **kwargs
        Further arguments for the measure. A measure at one state needs
        ``state``. Arguments that the measure does not take are ignored.

    Returns
    -------
    float
        The difference, rounded to ``config.numerics.precision`` decimal places.

    Raises
    ------
    ValueError
        If ``repertoire_distance`` is not given.
    TypeError
        If the measure needs a ``state`` and none is given, or it is of another
        kind.
    """
    if repertoire_distance is None:
        raise ValueError(
            "repertoire_distance must be provided explicitly; callers below "
            "the formalism boundary thread the measure object as a kwarg."
        )
    func = repertoire_distance
    if satisfies_stateful_distribution_measure(func):
        # (p, q, state) — caller threads ``state`` via kwargs. ``direction``
        # is not part of the stateful measure signature.
        try:
            state = kwargs.pop("state")
        except KeyError as exc:
            raise TypeError(
                f"StatefulDistributionMeasure "
                f"{getattr(func, 'name', repr(func))!r} requires a 'state' "
                f"keyword argument, but none was provided."
            ) from exc
        # Narrowed at runtime to the stateful ``(p, q, state)`` signature.
        distance = func(r1, r2, state)  # pyright: ignore[reportCallIssue]
    elif satisfies_distribution_measure(func):
        # (p, q) — may accept an optional ``direction`` parameter (e.g. EMD)
        # and/or additional keyword arguments. Pass only those that appear
        # in the measure's signature so unrecognized kwargs do not produce
        # signature-mismatch TypeErrors masquerading as bugs.
        sig_params, accepts_direction = _distribution_measure_params(func)
        dist_func: Any = func
        if kwargs:
            call_kwargs: dict[str, Any] = {
                name: value for name, value in kwargs.items() if name in sig_params
            }
            if accepts_direction:
                call_kwargs["direction"] = direction
            distance = dist_func(r1, r2, **call_kwargs)
        elif accepts_direction:
            distance = dist_func(r1, r2, direction=direction)
        else:
            distance = dist_func(r1, r2)
    else:
        observed_params = list(inspect.signature(func).parameters)
        raise TypeError(
            f"Cannot dispatch repertoire_distance with measure "
            f"{getattr(func, 'name', repr(func))!r}: signature parameters "
            f"{observed_params} do not match any registered measure Protocol "
            f"that takes two repertoires (DistributionMeasure or "
            f"StatefulDistributionMeasure)."
        )
    return round(distance, config.numerics.precision)
