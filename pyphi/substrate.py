# substrate.py
"""The substrate: a network of units and their transition probabilities.

Every analysis starts from a :class:`Substrate`. This module also has the functions that
search a substrate for its complexes, such as :func:`complexes`. They are methods of the
class as well.
"""

from __future__ import annotations

import hashlib
import inspect
import math
from collections.abc import Iterable
from collections.abc import Mapping
from collections.abc import Sequence
from functools import cached_property
from itertools import product
from typing import Any

import numpy as np
from numpy.typing import ArrayLike
from numpy.typing import NDArray

from . import connectivity
from . import convert
from . import utils
from . import validate
from ._substrate_search import _candidate_systems  # noqa: F401
from ._substrate_search import _evaluate_candidates  # noqa: F401
from ._substrate_search import _resolved_sia  # noqa: F401
from ._substrate_search import all_sias
from ._substrate_search import complexes
from ._substrate_search import irreducible_purviews
from ._substrate_search import irreducible_sias
from ._substrate_search import maximal_complex
from ._substrate_search import possible_complexes
from ._substrate_search import reachable_systems
from ._substrate_search import systems
from .cache.content import ContentCache
from .condensation import _sia_unit_indices  # noqa: F401
from .core.tpm import _display
from .core.tpm.factored import FactoredTPM
from .core.tpm.factored import StateSpace
from .core.tpm.factored import _repair_roundoff
from .core.tpm.factored import first_improbable_entry
from .core.tpm.factored import format_nonunit_sum
from .core.tpm.factored import probability_tolerance
from .core.tpm.joint import JointTPM
from .direction import Direction
from .display import HIGH
from .display import LOW
from .display import Description
from .display import Displayable
from .display import Row
from .display import Section
from .labels import UnitLabels
from .models.pandas import ToPandasMixin
from .numerics import relatively_close
from .serializable import Serializable
from .types import ConnectivityMatrix
from .types import Mechanism
from .types import Purview
from .types import UnitIndices

# Module-level cache for potential purviews, keyed on the substrate connectivity
# fingerprint. Shared across every substrate with the same ``cm`` (a single
# registered instance, not per-Substrate, so no registry leak).
_PURVIEW_CACHE = ContentCache("substrate.potential_purviews")


class _StateIndices(tuple[int, ...]):
    """A state given by the position of each unit's state in its list of states."""

    __slots__ = ()


def _state_index(value: Any, labels: tuple[Any, ...], unit: int) -> int:
    """Return the position of a state in a unit's list of states."""
    if value in labels:
        return labels.index(value)
    if (
        isinstance(value, (int, np.integer))
        and 0 <= value < len(labels)
        and not any(isinstance(label, (int, np.integer)) for label in labels)
    ):
        return int(value)
    raise ValueError(
        f"Invalid state: state[{unit}] = {value!r} is not in state_space[{unit}]; "
        f"unit {unit} has state labels {labels!r}"
    )


def _coerce_state_to_indices(
    state: Sequence[Any],
    state_space: tuple[tuple[Any, ...], ...],
) -> _StateIndices:
    """Return a state as positions in each unit's list of states.

    A state given in this form already is returned as it is. For units whose states are
    integers, the values are read as state labels. For units whose states are strings,
    they can be labels or positions.
    """
    validate.state_length(state, len(state_space))
    if isinstance(state, _StateIndices):
        validate.unit_states(state, tuple(map(len, state_space)))
        return state
    return _StateIndices(
        _state_index(value, labels, i)
        for i, (value, labels) in enumerate(zip(state, state_space, strict=True))
    )


def _has_multivalued_unit(state_space: StateSpace) -> bool:
    """Return whether any unit has more than two states."""
    if state_space is None:
        return False
    if isinstance(state_space, int):
        return state_space != 2
    if state_space and all(not isinstance(labels, tuple) for labels in state_space):
        return len(state_space) != 2  # one flat alphabet applied to every unit
    return any(len(labels) != 2 for labels in state_space)


def _alphabet_to_state_space(alphabet: int | Sequence[int]) -> StateSpace:
    """Return the list of integer states for each unit, given their number."""
    per_unit = isinstance(alphabet, Sequence)
    sizes = alphabet if per_unit else (alphabet,)
    if not all(isinstance(k, (int, np.integer)) and k >= 2 for k in sizes):
        raise ValueError(
            "alphabet must be an integer >= 2, or one such integer per "
            f"unit; got {alphabet!r}"
        )
    return (
        tuple(tuple(range(k)) for k in sizes)
        if per_unit
        else tuple(range(int(alphabet)))
    )


def _reject_unknown_options(caller: str, method: Any, options: dict[str, Any]) -> None:
    """Raise ``TypeError`` for an option that ``method`` does not take."""
    from pyphi.conf import reject_unknown_kwargs

    names = inspect.signature(method).parameters.keys() - {"self", "formalism"}
    reject_unknown_kwargs(caller, options, [*names, "subset"])


class Substrate(Displayable, ToPandasMixin, Serializable):
    """A network of units, described by its transition probabilities.

    The transition probabilities give, for each state of the network, the probability of
    each unit's next state. They are the causal model that the analysis is about, so
    they must hold for every state, whether or not the network visits it by itself. See
    :doc:`/howto/build-substrate`.

    Parameters
    ----------
    tpm : array_like or FactoredTPM
        The transition probabilities. For ``n`` binary units, the usual form is an array
        with one row for each of the ``2**n`` states and one column for each unit, which
        holds the probability that the unit is ON next. The state of the first unit
        changes fastest from row to row (see :ref:`little-endian-convention`). An array
        with one row and one column for each state, and one with an axis for each unit,
        are accepted too. See :doc:`/conventions`.
    cm : array_like, optional
        The connectivity matrix. ``cm[i][j]`` is 1 if unit ``i`` is an input to unit
        ``j``, and 0 if not. By default, every connection is considered possible, which
        is slower but gives the same results, with
        :ref:`one exception <substrate-connections>`.
    unit_labels : Sequence of str, optional
        A name for each unit. By default, ``u0``, ``u1`` and so on.
    marginals : Sequence of array_like or FactoredTPM, optional
        The transition probabilities of each unit separately, instead of ``tpm``. Each
        array has one axis for each unit's current state and a last axis for the unit's
        next state. :meth:`from_factors` takes smaller arrays, over the inputs only.
    state_space : Sequence, optional
        The names of each unit's states, if they are not 0 and 1. A single sequence
        applies to all units.
    alphabet : int or Sequence of int, optional
        The number of states of the units, or of each unit, instead of ``state_space``.
        The states are then 0, 1, 2 and so on.

    Raises
    ------
    ValueError
        If the array has an invalid shape or contains values that are not
        probabilities, or if ``cm`` lacks a connection that the probabilities imply.
    ~pyphi.exceptions.ConditionallyDependentError
        If the units' next states depend on each other, given the current state. See
        :doc:`/theory/conditional-independence`.

    See Also
    --------
    from_factors : For large networks in which each unit has few inputs.
    pyphi.substrate_generator : Substrates from connection weights or logic gates.
    pyphi.estimate.estimate_substrate : A substrate estimated from recorded data.

    Examples
    --------
    Two units that copy each other, each with a probability of error of 0.1:

    >>> import pyphi
    >>> tpm = [
    ...     [0.1, 0.1],  # A and B are OFF
    ...     [0.1, 0.9],  # A is ON, B is OFF
    ...     [0.9, 0.1],  # A is OFF, B is ON
    ...     [0.9, 0.9],  # A and B are ON
    ... ]
    >>> substrate = pyphi.Substrate(tpm, cm=[[0, 1], [1, 0]], unit_labels=("A", "B"))
    >>> round(pyphi.analyze(substrate, (0, 0)).phi, 4)
    0.304
    """

    def __init__(
        self,
        tpm: ArrayLike | dict[str, Any] | FactoredTPM | None = None,
        cm: ArrayLike | None = None,
        unit_labels: Sequence[str] | UnitLabels | None = None,
        *,
        marginals: Sequence[ArrayLike] | FactoredTPM | None = None,
        state_space: StateSpace = None,
        alphabet: int | Sequence[int] | None = None,
    ) -> None:
        if tpm is not None and marginals is not None:
            raise ValueError("Pass tpm= or marginals=, not both")
        if tpm is None and marginals is None:
            raise ValueError("Must pass tpm= (joint) or marginals= (factored)")
        if alphabet is not None and state_space is not None:
            raise ValueError("Pass alphabet= or state_space=, not both")

        # Translate the alphabet= shortcut to an integer state_space.
        if alphabet is not None:
            state_space = _alphabet_to_state_space(alphabet)

        if isinstance(tpm, FactoredTPM):
            marginals = tpm
        if isinstance(marginals, FactoredTPM):
            if state_space is not None:
                raise ValueError("a FactoredTPM already defines its state_space")
            if unit_labels is None:
                unit_labels = marginals.unit_labels
            self._factored_tpm = marginals
        elif marginals is not None:
            self._factored_tpm = FactoredTPM(factors=marginals, state_space=state_space)
        else:
            arr = self._coerce_joint_array(tpm, state_space=state_space, cm=cm)
            self._factored_tpm = FactoredTPM.from_joint(arr, state_space=state_space)

        self._cm, self._cm_hash = self._build_cm(cm)
        self._hash: int | None = None
        self._unit_indices = tuple(range(self.size))
        self._unit_labels = UnitLabels(unit_labels, self._unit_indices)
        labels = tuple(self._unit_labels)
        if isinstance(marginals, FactoredTPM) and labels != marginals.unit_labels:
            # Derive a labelled TPM without changing the caller's display metadata.
            self._factored_tpm = marginals._derive(
                [marginals.compact_factor(i) for i in self.unit_indices],
                [marginals.parents(i) for i in self.unit_indices],
                unit_labels=labels,
                keep_labels=False,
            )
        elif not isinstance(marginals, FactoredTPM):
            self._factored_tpm._unit_labels = labels

        validate.substrate(self)

    @staticmethod
    def _coerce_joint_array(
        tpm: NDArray[np.float64] | dict[str, Any] | Any,
        state_space: StateSpace = None,
        cm: ArrayLike | None = None,
    ) -> NDArray[np.float64]:
        """Return the transition probabilities as an array with one axis for each unit.

        All forms of ``tpm`` that :class:`Substrate` accepts are converted. The values
        are checked later, when the :class:`~pyphi.core.tpm.factored.FactoredTPM` is
        created.
        """
        if isinstance(tpm, dict):
            key = "_tpm" if "_tpm" in tpm else "tpm"
            data: Any = tpm[key]
        elif hasattr(tpm, "to_array"):
            # Guarded by the ``hasattr(tpm, 'to_array')`` check above.
            data = tpm.to_array()  # pyright: ignore[reportAttributeAccessIssue]
        else:
            data = tpm

        arr = np.asarray(data, dtype=np.float64)
        # The 2-D forms describe binary units only; multi-valued units need
        # the factored form or the explicit-alphabet joint array.
        if arr.ndim == 2 and _has_multivalued_unit(state_space):
            raise ValueError(
                "a 2-D TPM (state-by-unit or state-by-state) describes binary "
                "units, but state_space/alphabet gives a unit more than two "
                "states. For multi-valued units pass the factored form, "
                "marginals=[...] with one array per unit of shape "
                "(*alphabet_sizes, k_i), or the explicit-alphabet joint array "
                "of shape (*alphabet_sizes, n_units, max_alphabet)."
            )
        # Explicit-alphabet shape: (*alphabet_sizes, n_units, max_alphabet).
        # Detected when ndim == n + 2 with a leading per-axis alphabet block.
        # For binary substrates that's (2, ..., 2, n, 2) where ndim == n + 2
        # and the second-to-last axis equals n.
        if arr.ndim >= 3:
            n_candidate = int(arr.shape[-2])
            if (
                arr.ndim == n_candidate + 2
                and all(s >= 2 for s in arr.shape[:n_candidate])
                and arr.shape[-1] == max(arr.shape[:n_candidate])
            ):
                return arr

        # Otherwise normalize 2-D state-by-unit / state-by-state / binary
        # multidimensional forms to multidimensional state-by-unit. A square
        # 2-D array is state-by-state; everything else reshapes directly (the
        # reshape is idempotent for already-multidimensional input).
        #
        # A non-square 2-D array can only be a binary state-by-unit TPM, which
        # needs one row per input state: 2**n rows for n columns. Anything
        # else (e.g. 8 rows for 2 columns) would be silently reshaped into a
        # TPM over the wrong number of nodes.
        if arr.ndim == 2 and arr.shape[0] != arr.shape[1]:
            n = int(arr.shape[1])
            if arr.shape[0] != 2**n:
                raise ValueError(
                    f"cannot interpret a TPM with shape {arr.shape} as a 2-D "
                    f"state-by-unit TPM: expected 2**{n} = {2**n} rows for "
                    f"{n} (binary) nodes"
                )
        if arr.ndim == 2 and arr.shape[0] == arr.shape[1]:
            # State-by-state → state-by-unit silently drops any conditional
            # dependence between nodes; reject dependent TPMs unless opted out.
            from pyphi import exceptions
            from pyphi.conf import config as _config

            n_states = int(arr.shape[0])
            if n_states < 2 or n_states & (n_states - 1):
                raise ValueError(
                    f"a state-by-state TPM with {n_states} states cannot describe "
                    "binary units, which need 2**n states for n units. For "
                    "multi-valued units pass the factored form, marginals=[...] "
                    "with one array per unit of shape (*alphabet_sizes, k_i), "
                    "together with state_space= or alphabet=."
                )
            n_units = n_states.bit_length() - 1

            def row_label(row: int) -> str:
                state = convert.le_index2state(row, n_units)
                return f"row {row} (input state {state})"

            tol = probability_tolerance()
            bad = first_improbable_entry(arr, tol)
            if bad is not None:
                row, column = bad
                raise exceptions.InvalidTPM(
                    f"state-by-state TPM {row_label(row)}: the entry for next "
                    f"state {convert.le_index2state(column, n_units)} is "
                    f"{float(arr[bad])}, which is not a probability in [0, 1]"
                )
            sums = arr.sum(axis=1)
            off = np.flatnonzero(np.abs(sums - 1.0) > tol)
            if off.size:
                row = int(off[0])
                raise exceptions.InvalidTPM(
                    f"state-by-state TPM {row_label(row)} sums to "
                    f"{format_nonunit_sum(float(sums[row]), tol)}, not 1; each row "
                    "is the distribution of next states given that input state"
                )
            check = _config.infrastructure.validate_conditional_independence
            factors = convert._binary_marginals(
                _repair_roundoff(arr), tolerance=tol if check else None
            )
            if cm is not None and np.shape(cm) == (n_units, n_units):
                # A supplied topology declares exact constancies. Recover
                # those blurred by summing rounded products, only within
                # floating-point roundoff relative to *each* letter.
                rtol = 4 * n_units * np.finfo(float).eps
                states = tuple(range(n_units - 1))
                for source, absent in enumerate(np.asarray(cm) == 0):
                    if not absent.any():
                        continue
                    first, second = np.moveaxis(factors, source, 0)
                    close = relatively_close(second, first, rtol)
                    equal = absent & close.all(axis=(*states, -1))
                    second[..., equal, :] = first[..., equal, :]
            return factors
        try:
            return convert.to_multidimensional(arr)
        except ValueError as error:
            raise ValueError(
                f"cannot interpret a TPM with shape {arr.shape}: accepted "
                "forms are multidimensional state-by-unit (2, ..., 2, n), "
                "2-D state-by-unit (2**n, n), square state-by-state "
                "(S, S), or per-node marginals with an explicit state space"
            ) from error

    @property
    def tpm(self) -> FactoredTPM:
        """The transition probabilities, stored separately for each unit.

        For binary units, ``numpy.asarray(substrate.tpm)`` gives the table with one row
        for each state and one column for each unit. :meth:`joint_tpm` gives the array
        with one axis for each unit.
        """
        return self._factored_tpm

    @property
    def factored_tpm(self) -> FactoredTPM:
        """Another name for :attr:`tpm`."""
        return self._factored_tpm

    @property
    def state_space(self) -> tuple[tuple[Any, ...], ...]:
        """The states of each unit. For binary units, this is ``(0, 1)``."""
        return self._factored_tpm.state_space

    def joint_tpm(self) -> JointTPM:
        """Return the transition probabilities as one array.

        The array has one axis for each unit's current state, then an axis for the unit
        and an axis for its next state. In a network of three units,
        ``substrate.joint_tpm()[(0, 1, 1)][2, 1]`` is the probability that unit 2 is ON
        after the state (0, 1, 1).

        Returns
        -------
        JointTPM
            A read-only array. Units with fewer states than others have entries of 0 at
            the end of the last axis.

        Notes
        -----
        The size of the array doubles with each binary unit. It is computed at each
        call.
        """
        return JointTPM(self._factored_tpm.to_joint(), unit_labels=self._unit_labels)

    @classmethod
    def from_factored(
        cls,
        factored: FactoredTPM,
        cm: ArrayLike | None = None,
        unit_labels: Sequence[str] | UnitLabels | None = None,
    ) -> Substrate:
        """Create a substrate from a :class:`~pyphi.core.tpm.factored.FactoredTPM`.

        Parameters
        ----------
        factored : FactoredTPM
            The transition probabilities.
        cm : array_like, optional
            The connectivity matrix. By default, a unit's inputs are those that its
            table of probabilities has an axis for.
        unit_labels : Sequence of str, optional
            A name for each unit. By default, those of ``factored``.

        Returns
        -------
        Substrate
            The substrate.
        """
        return cls(factored, cm=cm, unit_labels=unit_labels)

    @classmethod
    def from_factors(
        cls,
        factors: Sequence[ArrayLike],
        parents: Sequence[Sequence[int]],
        *,
        cm: ArrayLike | None = None,
        state_space: StateSpace = None,
        alphabet: int | Sequence[int] | None = None,
        unit_labels: Sequence[str] | UnitLabels | None = None,
    ) -> Substrate:
        """Create a substrate from one table for each unit, over its inputs only.

        Use this for large networks in which each unit has few inputs. A table's size
        depends on the number of inputs, and not on the size of the network.

        Parameters
        ----------
        factors : Sequence of array_like
            The table of each unit. It has one axis for the current state of each input
            and a last axis for the unit's next state.
        parents : Sequence of Sequence of int
            The inputs of each unit, in the order of its table's axes.
        cm : array_like, optional
            The connectivity matrix. By default, it follows from ``parents``.
        state_space, alphabet, unit_labels : optional
            As for :class:`Substrate`.

        Returns
        -------
        Substrate
            The substrate.

        Examples
        --------
        Three units in a ring, each of which copies the one before it with a probability
        of error of 0.1:

        >>> import pyphi
        >>> copy = [[0.9, 0.1], [0.1, 0.9]]
        >>> ring = pyphi.Substrate.from_factors([copy] * 3, parents=[(2,), (0,), (1,)])
        >>> ring.cm.tolist()
        [[0, 1, 0], [0, 0, 1], [1, 0, 0]]
        """
        if alphabet is not None and state_space is not None:
            raise ValueError("Pass alphabet= or state_space=, not both")
        if alphabet is not None:
            state_space = _alphabet_to_state_space(alphabet)
        factored = FactoredTPM.from_factors(factors, parents, state_space=state_space)
        return cls(factored, cm=cm, unit_labels=unit_labels)

    def state_from_indices(self, indices: Sequence[int]) -> tuple[int, ...]:
        """Return a state from the position of each unit's state in its list of states.

        This is only needed for units whose states are integers in another order than 0,
        1, 2. For these, a plain tuple would be read as labels. States from
        :meth:`simulate` can be used directly.

        Parameters
        ----------
        indices : Sequence of int
            The position of each unit's state.

        Returns
        -------
        tuple[int, ...]
            The state, for :func:`pyphi.analyze`, :class:`~pyphi.system.System` or
            :func:`pyphi.analyze_trajectory`.
        """
        validate.state_length(indices, self.size)
        if any(not isinstance(i, (int, np.integer)) for i in indices):
            raise ValueError("state indices must be integers")
        state = _StateIndices(map(int, indices))
        validate.unit_states(state, self.tpm.alphabet_sizes)
        return state

    @property
    def cm(self) -> ConnectivityMatrix:
        """The connectivity matrix.

        Entry ``[i, j]`` is 1 if unit ``i`` is an input to unit ``j``, and 0 if not.
        """
        return self._cm

    @cached_property
    def _effective_cm(self) -> ConnectivityMatrix:
        """Connectivity matrix intersected with edges implied by the TPM.

        Drops declared connections that carry no causal dependence in the TPM,
        so purview eligibility does not depend on unused edges in ``cm``.
        """
        effective = (
            (self._cm != 0) & (self._factored_tpm._effective_cm_array() != 0)
        ).astype(int)
        effective.setflags(write=False)
        return effective

    @cached_property
    def _effective_cm_fingerprint(self) -> bytes:
        """blake2b-256 digest of effective connectivity (label-free)."""
        cm = np.ascontiguousarray(self._effective_cm).astype(np.int8, copy=False)
        h = hashlib.blake2b(digest_size=32)
        h.update(repr(cm.shape).encode())
        h.update(cm.tobytes())
        return h.digest()

    @cached_property
    def _cm_fingerprint(self) -> bytes:
        """A hash of the connectivity matrix.

        Potential purviews depend only on the connections, so substrates with the same
        connections share the cached result.
        """
        cm = np.ascontiguousarray(self._cm).astype(np.int8, copy=False)
        h = hashlib.blake2b(digest_size=32)
        h.update(repr(cm.shape).encode())
        h.update(cm.tobytes())
        return h.digest()

    @cached_property
    def _fingerprint(self) -> bytes:
        """A hash of everything that :meth:`__eq__` compares.

        It does not include any labels.
        """
        ftpm = self._factored_tpm
        h = hashlib.blake2b(digest_size=32)
        h.update(repr(ftpm.alphabet_sizes).encode())
        ess_parents, reduced = ftpm._essential_factors()
        h.update(repr(ess_parents).encode())
        for table in reduced:
            h.update(np.ascontiguousarray(table + 0.0).tobytes())
        h.update(self._cm_fingerprint)
        return h.digest()

    def _build_cm(self, cm: ArrayLike | None) -> tuple[ConnectivityMatrix, int]:
        """Return the connectivity matrix and its hash.

        Without a matrix, a unit's inputs are those that its table of probabilities has
        an axis for. For an array over all units, these are all units.
        """
        cm_array: ConnectivityMatrix
        if cm is None:
            cm_array = self._factored_tpm.parents_cm()
        else:
            array = np.asarray(cm)
            if array.dtype.kind not in "biuf" or not np.all((array == 0) | (array == 1)):
                raise ValueError("cm must contain only binary values 0 and 1")
            cm_array = array.astype(int)

        utils.np_immutable(cm_array)

        return (cm_array, utils.np_hash(cm_array))

    @property
    def connectivity_matrix(self) -> ConnectivityMatrix:
        """Another name for :attr:`cm`."""
        return self._cm

    @property
    def causally_significant_units(self) -> UnitIndices:
        """The units that have at least one input and at least one output.

        A system with any other unit has φₛ = 0.
        """
        return connectivity.causally_significant_units(self.cm)

    @property
    def size(self) -> int:
        """The number of units."""
        return len(self)

    @property
    def num_states(self) -> int:
        """The number of possible states, ``2**n`` for ``n`` binary units."""
        return math.prod(self._factored_tpm.alphabet_sizes)

    @property
    def unit_indices(self) -> UnitIndices:
        """The indices of the units, from 0 to ``size - 1``."""
        return self._unit_indices

    @property
    def unit_labels(self) -> UnitLabels:
        """The names of the units. It also converts between names and indices."""
        return self._unit_labels

    @cached_property
    def units(self) -> tuple[Any, ...]:
        """The units, each with its index, label and number of states."""
        from pyphi.core.unit import Unit

        return tuple(
            Unit(
                index=i,
                label=self._unit_labels.index2label(i),
                alphabet_size=int(k),
            )
            for i, k in enumerate(self._factored_tpm.alphabet_sizes)
        )

    def potential_purviews(
        self,
        direction: Direction,
        mechanism: Mechanism,
        max_order: int | None = None,
    ) -> list[Purview]:
        """Return the candidates for the purview of a mechanism's cause or effect.

        Purviews are left out if their connections with the mechanism fall into separate
        groups. They can't be the best: φ is zero, or a purview unit has no connection
        with the mechanism and φ is at least as large without it.

        Parameters
        ----------
        direction : Direction
            ``Direction.CAUSE`` or ``Direction.EFFECT``.
        mechanism : tuple[int, ...]
            The indices of the mechanism's units.
        max_order : int, optional
            Consider only purviews of at most this many units. By default, all sizes.

        Returns
        -------
        list[tuple[int, ...]]
            The purviews, as unit indices.
        """
        from pyphi.conf import config as _config

        mechanism = self.unit_labels.coerce_to_indices(mechanism)

        def compute() -> list[Purview]:
            all_purviews = utils.powerset(self._unit_indices, max_size=max_order)
            return irreducible_purviews(
                self._effective_cm, direction, mechanism, all_purviews
            )

        fp = self._effective_cm_fingerprint
        _PURVIEW_CACHE.observe(self, fp)
        return _PURVIEW_CACHE.get_or_compute(
            fp,
            (direction, mechanism, max_order),
            compute,
            store=_config.infrastructure.cache_potential_purviews,
        )

    # ---- substrate-level analysis ----
    #
    # Thin convenience methods that delegate to the formalism-agnostic
    # module-level functions defined below. ``sia`` and ``ces`` construct
    # a :class:`pyphi.system.System` over the requested node subset; the
    # remaining methods (``all_sias``, ``irreducible_sias``, ``complexes``,
    # ``maximal_complex``) walk the candidate space.

    def sia(
        self,
        state: tuple[Any, ...],
        *,
        subset: Iterable[int | str] | None = None,
        formalism: Any = None,
        **options: Any,
    ) -> Any:
        """Compute φₛ of one system, and what determines it.

        This is the same as :func:`pyphi.analyze` with ``compute="sia"``.

        Parameters
        ----------
        state : Sequence
            The current state of every unit, in order.
        subset : Iterable of int or str, optional
            The units of the system. By default, all units.
        formalism : str, optional
            An earlier version of IIT to use for this call, as in :func:`pyphi.analyze`.
        **options : Any
            Further options of :meth:`System.sia <pyphi.system.System.sia>`.

        Returns
        -------
        SystemIrreducibilityAnalysis
            φₛ (``phi``), the minimum partition, the specified state and the intrinsic
            information.
        """
        from pyphi.conf import presets
        from pyphi.system import System

        _reject_unknown_options("Substrate.sia", System.sia, options)
        with presets.use(formalism):
            return System(self, state, subset=subset).sia(**options)

    def ces(
        self,
        state: tuple[Any, ...],
        *,
        subset: Iterable[int | str] | None = None,
        formalism: Any = None,
        **options: Any,
    ) -> Any:
        """Compute the cause-effect structure of one system.

        This is the same as :func:`pyphi.analyze` with ``compute="ces"``.

        Parameters
        ----------
        state : Sequence
            The current state of every unit, in order.
        subset : Iterable of int or str, optional
            The units of the system. By default, all units.
        formalism : str, optional
            An earlier version of IIT to use for this call, as in :func:`pyphi.analyze`.
        **options : Any
            Further options of :meth:`System.ces <pyphi.system.System.ces>`.

        Returns
        -------
        CauseEffectStructure
            The distinctions and relations. Its ``big_phi`` is Φ.
        """
        from pyphi.conf import presets
        from pyphi.system import System

        _reject_unknown_options("Substrate.ces", System.ces, options)
        with presets.use(formalism):
            return System(self, state, subset=subset).ces(**options)

    def all_sias(
        self,
        state: tuple[Any, ...],
        *,
        candidates: Iterable[Any] | None = None,
        formalism: Any = None,
        parallel: bool | None = None,
        progress: bool | None = None,
    ) -> list[Any]:
        """Compute φₛ for every candidate system.

        This includes systems with φₛ = 0. A system with φₛ > 0 is not necessarily a
        complex. Use :meth:`complexes` for those.

        Parameters
        ----------
        state : Sequence
            The current state of every unit, in order.
        candidates : Iterable of Sequence of int or str, optional
            The systems to evaluate, each as a set of units. By default, all of them,
            except for some that must have φₛ = 0.
        formalism : str, optional
            An earlier version of IIT to use for this call, as in :func:`pyphi.analyze`.
        parallel : bool, optional
            Whether to evaluate systems in several processes. By default, the
            configuration decides.
        progress : bool, optional
            Whether to show a progress bar. By default, the configuration decides.

        Returns
        -------
        list[SystemIrreducibilityAnalysis]
            The analysis of each system.
        """
        return all_sias(
            self,
            state,
            candidates=candidates,
            formalism=formalism,
            parallel=parallel,
            progress=progress,
        )

    def irreducible_sias(
        self,
        state: tuple[Any, ...],
        *,
        candidates: Iterable[Any] | None = None,
        formalism: Any = None,
        parallel: bool | None = None,
        progress: bool | None = None,
    ) -> list[Any]:
        """Compute φₛ for every candidate system, and return those with φₛ > 0.

        These systems can overlap, so they are not all complexes. Use :meth:`complexes`
        for those.

        Parameters
        ----------
        state : Sequence
            The current state of every unit, in order.
        candidates, formalism, parallel, progress : optional
            As for :meth:`all_sias`.

        Returns
        -------
        list[SystemIrreducibilityAnalysis]
            The analysis of each system.
        """
        return irreducible_sias(
            self,
            state,
            candidates=candidates,
            formalism=formalism,
            parallel=parallel,
            progress=progress,
        )

    def complexes(
        self,
        state: tuple[Any, ...],
        *,
        candidates: Iterable[Any] | None = None,
        formalism: Any = None,
        parallel: bool | None = None,
        progress: bool | None = None,
    ) -> Any:
        """Find the complexes of the substrate in a state.

        The system with the largest φₛ is a complex. All systems that share units with
        it are excluded, and the rule is applied again to the rest (Albantakis et al.
        2023, Eq. 25).

        Parameters
        ----------
        state : Sequence
            The current state of every unit, in order.
        candidates, formalism, parallel, progress : optional
            As for :meth:`all_sias`.

        Returns
        -------
        tuple[Complex, ...]
            The complexes, from the largest φₛ to the smallest. It is empty if no system
            has φₛ > 0.

        Notes
        -----
        Up to ``2**n - 1`` systems are analyzed for ``n`` units. See :func:`complexes`
        for what happens if several systems tie.

        Examples
        --------
        >>> import pyphi
        >>> substrate = pyphi.examples.iit4_2023_fig1a_substrate()
        >>> for found in substrate.complexes((0, 1, 1)):
        ...     print(found.unit_indices, round(found.phi, 4))
        (2,) 0.2122
        (0, 1) 0.0405
        """
        return complexes(
            self,
            state,
            candidates=candidates,
            formalism=formalism,
            parallel=parallel,
            progress=progress,
        )

    def maximal_complex(
        self,
        state: tuple[Any, ...],
        *,
        candidates: Iterable[Any] | None = None,
        formalism: Any = None,
        parallel: bool | None = None,
        progress: bool | None = None,
    ) -> Any:
        """Find the complex with the largest φₛ in a state.

        Parameters
        ----------
        state : Sequence
            The current state of every unit, in order.
        candidates, formalism, parallel, progress : optional
            As for :meth:`all_sias`.

        Returns
        -------
        Complex
            The complex. If there is none, it has no units and φₛ = 0, and is false in a
            condition such as ``if found:``.
        """
        return maximal_complex(
            self,
            state,
            candidates=candidates,
            formalism=formalism,
            parallel=parallel,
            progress=progress,
        )

    def __len__(self) -> int:
        """The number of units."""
        return self.tpm.shape[-1]

    def _to_pandas(self):
        return self.factored_tpm.to_pandas()

    def _describe(self, verbosity: int) -> Description:
        if self.size <= _display.MAX_GRID_COLUMNS:
            compact = f"Substrate({self.tpm._compact_repr()}, cm={self.cm})"
        else:
            edges = int(np.count_nonzero(self.cm))
            compact = f"Substrate({self.tpm._compact_repr()}, edges={edges})"
        if verbosity == LOW:
            return Description(title="Substrate", compact=compact)
        labels = [str(label) for label in self.unit_labels]
        label_summary = _display.format_items(labels)
        alphabet = self.tpm.alphabet_sizes
        if all(a == 2 for a in alphabet):
            state_space = "binary"
        elif len(alphabet) <= _display.MAX_GRID_COLUMNS:
            state_space = f"alphabets {tuple(alphabet)}"
        elif all(a == alphabet[0] for a in alphabet):
            state_space = f"{alphabet[0]}-valued"
        else:
            state_space = f"alphabets ({alphabet[0]}, …, {alphabet[-1]})"
        conn_rows: tuple[Row, ...] = ()
        if self.size > _display.MAX_GRID_COLUMNS:
            edges = int(np.count_nonzero(self.cm))
            possible = self.size * self.size
            conn_rows = (
                Row("Edges", f"{edges} / {possible} ({100 * edges / possible:.1f}%)"),
            )
        sections = [
            Section(
                rows=(
                    Row("Units", label_summary),
                    Row("State space", state_space),
                )
            ),
            Section(
                label="Connectivity",
                rows=conn_rows,
                body=(_display.connectivity_grid(labels, self.cm),),
            ),
        ]
        if verbosity >= HIGH:  # the embedded TPM grid is the heavy part
            sections.append(Section(label="TPM", body=self.tpm.grid_section().body))
        return Description(
            title="Substrate",
            subtitle=f"{self.size} units · {label_summary}",
            sections=tuple(sections),
            compact=compact,
        )

    def __eq__(self, other: object) -> bool:
        """Return whether another substrate has the same probabilities and connections.

        Labels are ignored. The probabilities are compared exactly, so two substrates
        that were built in different ways can be unequal because of rounding.
        """
        return (
            isinstance(other, Substrate)
            and np.array_equal(self.cm, other.cm)
            and self._factored_tpm._same_dynamics(other._factored_tpm)
        )

    def __ne__(self, other: object) -> bool:
        return not self.__eq__(other)

    def __getstate__(self) -> dict[str, Any]:
        """Leave out the hash, which is different in each process."""
        return {**self.__dict__, "_hash": None}

    def __setstate__(self, state: dict[str, Any]) -> None:
        """Restore the substrate, with a connectivity matrix that cannot be changed."""
        self.__dict__.update(state)
        self._hash = None
        utils.np_immutable(self._cm)

    def __hash__(self) -> int:
        if self._hash is None:
            self._hash = hash(
                (self._factored_tpm._canonical_dynamics_hash(), self._cm_hash)
            )
        return self._hash

    def to_networkx(self, connectivity: str = "inferred") -> Any:
        """Return the connections as a NetworkX graph with the unit labels as nodes.

        This needs the ``visualize`` extra.

        Parameters
        ----------
        connectivity : {"inferred", "declared"}, optional
            ``"inferred"`` (the default) includes the connections that make a difference
            to the transition probabilities. ``"declared"`` includes those of ``cm``.

        Returns
        -------
        networkx.DiGraph
            The graph.
        """
        from pyphi import graph

        return graph.substrate_to_networkx(self, connectivity)

    @classmethod
    def from_networkx(
        cls, graph: Any, tpm: Any, *, unit_labels: Any = None
    ) -> Substrate:
        """Create a substrate from a NetworkX graph of its connections.

        This needs the ``visualize`` extra.

        Parameters
        ----------
        graph : networkx.DiGraph
            The connections, with one node for each unit. Edge attributes, such as
            weights, are ignored.
        tpm : array_like
            The transition probabilities, as for :class:`Substrate`.
        unit_labels : Sequence, optional
            The nodes of the graph in the order of the units in ``tpm``. By default, the
            order of the graph.

        Returns
        -------
        Substrate
            The substrate.

        Raises
        ------
        ValueError
            If the graph lacks a connection that the transition probabilities imply.
        """
        from pyphi import graph as graph_module

        return graph_module.substrate_from_networkx(graph, tpm, unit_labels=unit_labels)

    def to_graphml(self, path: str, connectivity: str = "inferred") -> None:
        """Write the connections to a GraphML file, which many graph programs can read.

        This needs the ``visualize`` extra.

        Parameters
        ----------
        path : str
            The file to write.
        connectivity : {"inferred", "declared"}, optional
            Which connections to include, as for :meth:`to_networkx`.
        """
        from pyphi import graph

        graph.to_graphml(self, path, connectivity)

    def to_adjacency(self, connectivity: str = "inferred") -> Any:
        """Return the connections as a table with the unit labels.

        Parameters
        ----------
        connectivity : {"inferred", "declared"}, optional
            Which connections to include, as for :meth:`to_networkx`.

        Returns
        -------
        pandas.DataFrame
            A table with 1 in row ``A`` and column ``B`` if unit A is an input to unit
            B.
        """
        from pyphi import graph

        return graph.to_adjacency(self, connectivity)

    def to_dbn(self) -> Any:
        """Return the substrate as a dynamic Bayesian network in NetworkX.

        This needs the ``visualize`` extra.

        Returns
        -------
        networkx.DiGraph
            A graph with two nodes for each unit ``X``: ``(X, 0)`` for its current state
            and ``(X, 1)`` for its next state. The latter has the attributes ``parents``
            and ``cpd``, its table of conditional probabilities.
        """
        from pyphi import graph

        return graph.substrate_to_dbn(self)

    def to_dbn_dict(self) -> dict:
        """Return the substrate as a dynamic Bayesian network in a dictionary.

        Returns
        -------
        dict
            ``"variables"`` gives the number of states of each unit. ``"edges"`` lists
            pairs of an input and the unit that it affects. ``"cpds"`` gives, for each
            unit, its inputs as ``"parents"`` and its conditional probabilities as
            ``"table"``.
        """
        from pyphi import graph

        return graph.substrate_to_dbn_dict(self)

    def _fixed_indices(self, fixed: Mapping[int | str, Any]) -> dict[int, int]:
        """Return units and the states to fix them in, as indices."""
        indices = self.unit_labels._ordered_indices(fixed.keys())
        return {
            i: _state_index(state, self.state_space[i], i)
            for i, state in zip(indices, fixed.values(), strict=True)
        }

    def intervene(self, clamp: Mapping[int | str, Any]) -> Substrate:
        """Return a copy in which some units always go to a given state.

        These units no longer depend on their inputs, but still affect their outputs. In
        a simulation, this has the same effect as holding the units in these states.

        Parameters
        ----------
        clamp : Mapping[int or str, Any]
            The units and the state to hold each in, such as ``{"A": 1}``.

        Returns
        -------
        Substrate
            The changed substrate.

        See Also
        --------
        inactivate : Remove the units' effects as well.
        """
        fixed = self._fixed_indices(clamp)
        tables = [self.tpm.compact_factor(i) for i in self.unit_indices]
        parents = [self.tpm.parents(i) for i in self.unit_indices]
        cm = self.cm.copy()
        for i, state in fixed.items():
            delta = np.zeros(len(self.state_space[i]))
            delta[state] = 1
            tables[i] = delta
            parents[i] = ()
            cm[:, i] = 0
        return type(self)(self.tpm._derive(tables, parents), cm=cm)

    def lesion(
        self,
        edges: Iterable[Any] | None = None,
        targets: Iterable[int | str] | None = None,
        *,
        sources: Iterable[int | str] | None = None,
    ) -> Substrate:
        """Return a copy in which some connections are cut.

        A unit whose input is cut behaves as if that input were in each of its states
        with equal probability.

        Parameters
        ----------
        edges : Iterable of pairs, optional
            The connections to cut, each as an input and the unit that receives it, such
            as ``[("A", "B"), ("C", "B")]``.
        targets : Iterable of int or str, optional
            With ``sources``, cut every connection from one of the sources to one of the
            targets.
        sources : Iterable of int or str, optional
            See ``targets``.

        Returns
        -------
        Substrate
            The changed substrate.

        Examples
        --------
        >>> import pyphi
        >>> substrate = pyphi.examples.iit4_2023_fig1a_substrate()
        >>> cut = substrate.lesion([("A", "B")])
        >>> [found.unit_indices for found in cut.complexes((0, 1, 1))]
        [(0, 1, 2)]
        """
        if sources is not None:
            if edges is not None or targets is None:
                raise TypeError("pass either edges or both sources and targets")
            edges = sources
        if edges is None:
            raise TypeError("pass directed edges or both sources and targets")
        if targets is not None:
            edges = product(
                self.unit_labels.coerce_to_indices(edges),
                self.unit_labels.coerce_to_indices(targets),
            )
        cuts: dict[int, set[int]] = {}
        cm = self.cm.copy()
        for edge in edges:
            if isinstance(edge, str):
                raise TypeError("each edge must be a (source, target) pair")
            source, target = edge
            (i,) = self.unit_labels.coerce_to_indices((source,))
            (j,) = self.unit_labels.coerce_to_indices((target,))
            cuts.setdefault(j, set()).add(i)
            cm[i, j] = 0
        tables = [self.tpm.compact_factor(i) for i in self.unit_indices]
        parents = [self.tpm.parents(i) for i in self.unit_indices]
        for target, removed in cuts.items():
            axes = tuple(axis for axis, p in enumerate(parents[target]) if p in removed)
            if axes:
                # Use the parent order of FactoredTPM.marginalize_out so that
                # severing the same inputs gives the same floating-point mean.
                table = tables[target]
                for axis in axes:
                    table = table.mean(axis=axis, keepdims=True)
                tables[target] = table.squeeze(axis=axes)
                parents[target] = tuple(p for p in parents[target] if p not in removed)
        return type(self)(self.tpm._derive(tables, parents), cm=cm)

    def plot(self, **kwargs: Any) -> Any:
        """Plot the probability of each next state, given each current state.

        This needs the ``visualize`` extra.

        Parameters
        ----------
        **kwargs : Any
            Options for :func:`pyphi.visualize.plot_tpm`.

        Returns
        -------
        tuple[matplotlib.figure.Figure, matplotlib.axes.Axes]
            The figure and its axes. The states are listed with the first unit changing
            fastest.
        """
        from pyphi.visualize import plot_tpm
        from pyphi.visualize.connectivity import MAX_TPM_STATES
        from pyphi.visualize.connectivity import state_by_state

        max_states = kwargs.get("max_states", MAX_TPM_STATES)
        matrix = state_by_state(self, max_states=max_states)
        sizes = tuple(int(k) for k in self.tpm.alphabet_sizes)
        if "states" not in kwargs:
            kwargs["states"] = [
                str(tuple(self.state_space[i][value] for i, value in enumerate(state)))
                for state in utils.all_states(sizes)
            ]
        return plot_tpm(matrix, **kwargs)

    def inactivate(self, fixed: Mapping[int | str, Any]) -> Substrate:
        """Return a copy in which some units are fixed in one state.

        The other units behave as if an inactivated unit were always in that state, and
        its outgoing connections are removed. It therefore has no cause-effect power,
        and cannot be part of a complex.

        Parameters
        ----------
        fixed : Mapping[int or str, Any]
            The units and the state to fix each in, such as ``{"E": 0}``.

        Returns
        -------
        Substrate
            The changed substrate. It has the same units and labels.

        Raises
        ------
        ValueError
            If a unit or a state does not exist.

        Notes
        -----
        An *inactivated* unit is not the same as an *inactive* one. An inactive unit is
        off, but could have been on, so it can still contribute distinctions and
        relations. Albantakis et al. (2023), Fig. 7, compare the two.

        Examples
        --------
        After unit E is inactivated, it has no outputs:

        >>> import pyphi
        >>> substrate = pyphi.examples.iit4_2023_fig7_substrate()
        >>> inactivated = substrate.inactivate({"E": 0})
        >>> inactivated.cm[4].tolist()
        [0, 0, 0, 0, 0]
        """
        frozen = self._fixed_indices(fixed)
        cm = np.array(self.cm, dtype=int)
        cm[list(frozen), :] = 0
        return type(self).from_factored(
            self.factored_tpm.condition(frozen), cm=cm, unit_labels=self.unit_labels
        )

    def simulate(
        self,
        initial_state: Sequence[Any] | None = None,
        timesteps: int | None = 100,
        clamp: Iterable[Mapping[int | str, Any]] | Mapping[int | str, Any] | None = None,
        *,
        rng: np.random.Generator | None = None,
        seed: int | None = None,
    ) -> list[tuple[int, ...]]:
        """Simulate how the state changes over time.

        At each step, every unit's next state is drawn at random from its probabilities.

        Parameters
        ----------
        initial_state : Sequence, optional
            The first state. By default, it is drawn at random.
        timesteps : int, optional
            The number of states to return, including the first. By default, 100.
        clamp : Mapping or Iterable of Mapping, optional
            Units to hold in a state, such as ``{"A": 1}``. To change this over time,
            give one mapping for each time step.
        rng : numpy.random.Generator, optional
            The random number generator to use.
        seed : int, optional
            A seed for a new generator. The same seed gives the same states.

        Returns
        -------
        list[tuple[int, ...]]
            The state at each time step. :func:`pyphi.analyze_trajectory` accepts it
            directly.

        Examples
        --------
        >>> import pyphi
        >>> substrate = pyphi.examples.iit4_2023_fig1a_substrate()
        >>> len(substrate.simulate((0, 1, 1), timesteps=5, seed=0))
        5
        """
        from pyphi.dynamics import simulate

        return simulate(
            self,
            initial_state=initial_state,
            timesteps=timesteps,
            clamp=clamp,
            rng=rng,
            seed=seed,
        )


__all__ = [
    "Substrate",
    "all_sias",
    "complexes",
    "irreducible_purviews",
    "irreducible_sias",
    "maximal_complex",
    "possible_complexes",
    "reachable_systems",
    "systems",
]


# Keep the public search functions' canonical module as ``pyphi.substrate``
# so Sphinx autosummary, help(), and pickle attribute them here rather than
# to the private implementation module ``pyphi._substrate_search``.
def _set_public_module() -> None:
    """Show this module as the origin of the search functions."""
    for fn in (
        all_sias,
        complexes,
        irreducible_purviews,
        irreducible_sias,
        maximal_complex,
        possible_complexes,
        reachable_systems,
        systems,
    ):
        fn.__module__ = __name__


_set_public_module()
del _set_public_module
