# substrate.py
"""Represents the substrate of interest.

This is the primary object of PyPhi and the context of all φ and Φ
computation.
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
from typing import TYPE_CHECKING
from typing import Any

import numpy as np
from numpy.typing import ArrayLike
from numpy.typing import NDArray

from . import connectivity
from . import convert
from . import utils
from . import validate
from .cache.content import ContentCache
from .condensation import Candidate
from .condensation import _config_iit_version
from .condensation import _sia_unit_indices
from .condensation import exclusion_cascade
from .condensation import exclusion_records
from .condensation import iit3_exclusion_cascade
from .core.tpm import _display
from .core.tpm.factored import FactoredTPM
from .core.tpm.factored import StateSpace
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
from .labels import _is_sequence
from .models.pandas import ToPandasMixin
from .serializable import Serializable
from .types import ConnectivityMatrix
from .types import Mechanism
from .types import Purview
from .types import UnitIndices

if TYPE_CHECKING:
    from .system import System

# Module-level cache for potential purviews, keyed on the substrate connectivity
# fingerprint. Shared across every substrate with the same ``cm`` (a single
# registered instance, not per-Substrate, so no registry leak).
_PURVIEW_CACHE = ContentCache("substrate.potential_purviews")


class _StateIndices(tuple[int, ...]):
    """A substrate state already expressed in the TPM's positional indices."""

    __slots__ = ()


def _state_index(value: Any, labels: tuple[Any, ...], unit: int) -> int:
    """Resolve a public state value against one unit's alphabet."""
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
    """Resolve user state labels once and preserve explicitly indexed states.

    An integer-valued alphabet uses its declared labels. For a string
    alphabet, either a label or its zero-based index identifies a state.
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
    """Whether ``state_space`` (any accepted spelling) gives a unit more than
    two states. ``None`` means binary."""
    if state_space is None:
        return False
    if isinstance(state_space, int):
        return state_space != 2
    if state_space and all(not isinstance(labels, tuple) for labels in state_space):
        return len(state_space) != 2  # one flat alphabet applied to every unit
    return any(len(labels) != 2 for labels in state_space)


def _alphabet_to_state_space(alphabet: int | Sequence[int]) -> StateSpace:
    """Translate the ``alphabet=`` shortcut to an integer ``state_space``."""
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
    """A substrate of nodes.

    Represents the substrate under analysis and holds auxiliary data about it.

    The TPM is stored canonically as a :class:`~pyphi.core.tpm.factored.FactoredTPM`
    (per-node-factored conditional). ``substrate.tpm`` returns this
    ``FactoredTPM`` directly. The joint conditional ndarray is available on
    demand via :meth:`joint_tpm`.

    Two mutually exclusive forms of TPM input are accepted — exactly one must
    be supplied:

    * **Joint form** (``tpm=``): a standard joint conditional array.  Accepted
      shapes are 2-D state-by-unit ``(s, n)``, 2-D state-by-state ``(s, s)``,
      or multidimensional state-by-unit ``[2]*n + [n]``.  Row indices follow
      the little-endian convention (see :ref:`little-endian-convention`).
      An existing :class:`~pyphi.core.tpm.factored.FactoredTPM` can also be
      passed directly, preserving its state space and unit names.

    * **Factored form** (``marginals=``): a sequence of per-node conditional
      arrays, one per node.  Each factor has shape
      ``(*alphabet_sizes, alphabet_size_i)``.

    Parameters
    ----------
    tpm : numpy.ndarray or FactoredTPM
        The transition probabilities as an array or a factored TPM.
    cm : numpy.ndarray, optional
        A square binary adjacency matrix indicating the connections between
        nodes in the substrate. ``cm[i][j] == 1`` means that node ``i`` is
        connected to node ``j`` (see :ref:`cm-conventions`). If no connectivity
        matrix is given, PyPhi assumes that every node is connected to every
        node (including itself).
    unit_labels : tuple[str] or :class:`~pyphi.labels.UnitLabels`, optional
        Human-readable labels for each node in the substrate.
    marginals : sequence of numpy.ndarray or FactoredTPM, optional
        Per-node conditional arrays (factored form). Mutually exclusive with
        ``tpm``.
    state_space : optional
        The state space for the substrate nodes. Accepts a uniform-flat integer
        alphabet size, a tuple of per-node label tuples ``((labels_0, ...),
        (labels_1, ...), ...)``, or a single flat tuple of labels applied
        uniformly to every node. When ``None``, defaults to binary ``(0, 1)``
        per node.
    alphabet : int or sequence of int, optional
        Shortcut for integer state labels. An integer gives every unit that
        many states, ``state_space=tuple(range(alphabet))``; a sequence gives
        one size per unit. Mutually exclusive with ``state_space``.

    See Also
    --------
    from_factored : Build a ``Substrate`` directly from an existing
        :class:`~pyphi.core.tpm.factored.FactoredTPM`.

    Examples
    --------
    In a 3-node binary substrate, ``the_substrate.joint_tpm()[(0, 0, 1)]``
    gives, for each node at *t*, the per-alphabet-value distribution given that
    the state at *t* − 1 was N₀ = 0, N₁ = 0, N₂ = 1; e.g.
    ``the_substrate.joint_tpm()[(0, 0, 1)][i, 1]`` is the probability that node
    ``i`` at *t* takes value 1.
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
            arr = self._coerce_joint_array(tpm, state_space=state_space)
            self._factored_tpm = FactoredTPM.from_joint(arr, state_space=state_space)

        self._cm, self._cm_hash = self._build_cm(cm)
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
    ) -> NDArray[np.float64]:
        """Coerce supported ``tpm=`` argument forms to a joint ndarray.

        Accepts binary 2-D state-by-unit, 2-D state-by-state, and
        multidimensional state-by-unit arrays, normalizing them to
        multidimensional state-by-unit form so callers don't have to
        pre-reshape. Also accepts the explicit-alphabet shape
        ``(*alphabet_sizes, n_units, max_alphabet)`` produced by
        :meth:`joint_tpm`, which is forwarded as-is to ``FactoredTPM.from_joint``.
        Probability validation happens downstream in ``FactoredTPM``.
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
            sbn = convert.state_by_state2state_by_unit(arr)
            check_independence = _config.infrastructure.validate_conditional_independence
            if check_independence and not np.allclose(
                arr - convert.state_by_unit2state_by_state(sbn), 0.0, atol=tol, rtol=0
            ):
                raise exceptions.ConditionallyDependentError(
                    "the state-by-state TPM is not conditionally independent: "
                    "the units' next states depend on one another given the "
                    "input state, so the TPM is not the product of one "
                    "distribution per unit. This indicates a common cause "
                    "missing from the substrate; add it as a unit. See "
                    "https://pyphi.readthedocs.io/en/latest/theory/"
                    "conditional-independence.html"
                )
            return sbn.astype(np.float64)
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
        """The per-node-factored conditional TPM of the substrate."""
        return self._factored_tpm

    @property
    def factored_tpm(self) -> FactoredTPM:
        """Alias for :attr:`tpm` — explicit per-node-factored access."""
        return self._factored_tpm

    @property
    def state_space(self) -> tuple[tuple[Any, ...], ...]:
        """Per-node label tuples, delegated from the underlying FactoredTPM."""
        return self._factored_tpm.state_space

    def joint_tpm(self) -> JointTPM:
        """The joint conditional TPM as a read-only :class:`JointTPM` view.

        The joint peer of :attr:`tpm` (the factored form). Materializes
        ``P(sₜ₊₁ | sₜ)`` from the factored storage in the explicit-alphabet
        layout ``[a_1, ..., a_N, N, max_alphabet]`` for both binary and k-ary
        substrates: per row, axis ``-1`` holds factor ``i``'s distribution in
        slots ``[:alphabet_sizes[i]]``, with trailing slots zero when alphabets
        are heterogeneous. The returned view is array-convertible
        (``numpy.asarray``) and indexable. Recomputes on every call (no cache);
        callers needing it repeatedly should cache locally.
        """
        return JointTPM(self._factored_tpm.to_joint(), unit_labels=self._unit_labels)

    @classmethod
    def from_factored(
        cls,
        factored: FactoredTPM,
        cm: ArrayLike | None = None,
        unit_labels: Sequence[str] | UnitLabels | None = None,
    ) -> Substrate:
        """Construct a Substrate from an existing FactoredTPM."""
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
        """Construct a Substrate directly from per-unit tables over their parents.

        This is the direct constructor for sparse substrates: memory and
        construction time scale with each unit's in-degree rather than ``2**N``,
        with no limit on the number of units. When ``cm`` is omitted,
        connectivity is derived from ``parents``.

        Parameters
        ----------
        factors : Sequence[ArrayLike]
            One table per unit, of shape ``(*(a_p for p in parents[i]), a_i)``.
        parents : Sequence[Sequence[int]]
            For each unit, the distinct units its table is indexed by.
        cm : ArrayLike, optional
            Explicit connectivity matrix. Defaults to the adjacency matrix
            declared by ``parents``.
        state_space, alphabet, unit_labels : optional
            As for :class:`Substrate`.
        """
        if alphabet is not None and state_space is not None:
            raise ValueError("Pass alphabet= or state_space=, not both")
        if alphabet is not None:
            state_space = _alphabet_to_state_space(alphabet)
        factored = FactoredTPM.from_factors(factors, parents, state_space=state_space)
        return cls(factored, cm=cm, unit_labels=unit_labels)

    def state_from_indices(self, indices: Sequence[int]) -> tuple[int, ...]:
        """Return a validated positional state for System, analyze or a trajectory.

        Use this for index-valued input such as a simulated trajectory when
        the unit state labels are themselves integers in a different order.
        """
        validate.state_length(indices, self.size)
        if any(not isinstance(i, (int, np.integer)) for i in indices):
            raise ValueError("state indices must be integers")
        state = _StateIndices(map(int, indices))
        validate.unit_states(state, self.tpm.alphabet_sizes)
        return state

    @property
    def cm(self) -> ConnectivityMatrix:
        """np.ndarray: The substrate's connectivity matrix.

        A square binary adjacency matrix indicating the connections between
        nodes in the substrate.
        """
        return self._cm

    @cached_property
    def _cm_fingerprint(self) -> bytes:
        """blake2b-256 digest of the connectivity matrix (label-free).

        The exact dependency of :meth:`potential_purviews`, which reads only
        ``cm``; substrates that share a topology but differ in TPM weights
        share this fingerprint and so share their potential-purview results.
        """
        cm = np.ascontiguousarray(self._cm).astype(np.int8, copy=False)
        h = hashlib.blake2b(digest_size=32)
        h.update(repr(cm.shape).encode())
        h.update(cm.tobytes())
        return h.digest()

    @cached_property
    def _fingerprint(self) -> bytes:
        """blake2b-256 digest of the full label-free substrate math identity.

        Covers exactly what :meth:`__eq__` compares: alphabet sizes, each
        unit's essential parents and reduced factor bytes (``+ 0.0`` folds
        ``-0.0``), and the connectivity. Excludes ``unit_labels`` /
        ``state_space`` labels. Uses compact parent-indexed factors so it
        scales past NumPy's 64-axis limit.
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
        """Convert the passed CM to the proper format, or derive it from the
        TPM's declared parents (all-ones for dense TPMs, sparse for factored
        TPMs that declare fewer parents).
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
        """np.ndarray: Alias for ``cm``."""
        return self._cm

    @property
    def causally_significant_units(self) -> UnitIndices:
        """See :func:`pyphi.connectivity.causally_significant_units`."""
        return connectivity.causally_significant_units(self.cm)

    @property
    def size(self) -> int:
        """int: The number of nodes in the substrate."""
        return len(self)

    @property
    def num_states(self) -> int:
        """int: The number of possible states of the substrate."""
        return math.prod(self._factored_tpm.alphabet_sizes)

    @property
    def unit_indices(self) -> UnitIndices:
        """tuple[int]: The indices of nodes in the substrate.

        This is equivalent to ``tuple(range(substrate.size))``.
        """
        return self._unit_indices

    @property
    def unit_labels(self) -> UnitLabels:
        """tuple[str]: The labels of units in the substrate."""
        return self._unit_labels

    @cached_property
    def units(self) -> tuple[Any, ...]:
        """tuple[Unit, ...]: The atomic units of the substrate."""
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
        """All purviews which are not clearly reducible for a mechanism.

        Depends only on connectivity, so the result is cached on
        ``_cm_fingerprint`` and shared across every substrate with the same
        ``cm`` (a parameter sweep over a fixed topology reuses it). The cache
        key includes ``max_order``, so bounded and unbounded results never
        alias.

        Parameters
        ----------
        direction : Direction
            ``CAUSE`` or ``EFFECT``.
        mechanism : tuple[int, ...]
            The mechanism which all purviews are checked for reducibility over.
        max_order : int, optional
            Enumerate only purviews of at most this many units. Since
            reducibility is checked per purview, the result equals the
            unbounded result filtered to the cap — but the enumeration never
            constructs the larger candidates, which matters on large
            substrates. If None, all orders are enumerated.

        Returns
        -------
        list[tuple[int, ...]]
            All purviews which are irreducible over ``mechanism``.
        """
        from pyphi.conf import config as _config

        mechanism = self.unit_labels.coerce_to_indices(mechanism)

        def compute() -> list[Purview]:
            all_purviews = utils.powerset(self._unit_indices, max_size=max_order)
            return irreducible_purviews(self.cm, direction, mechanism, all_purviews)

        fp = self._cm_fingerprint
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
        """Return the SIA of one candidate system over this substrate.

        Parameters
        ----------
        state : tuple
            The state of the substrate's units.
        subset : optional
            The units of the candidate system, by index or label. ``None``
            uses the whole substrate.
        formalism : str, mapping, or None, optional
            The version of IIT, selected as by :func:`pyphi.analyze`, for
            this call only. ``None`` uses the active configuration.
        **options
            The options of :meth:`pyphi.system.System.sia`. Any other name
            raises ``TypeError``.

        Returns
        -------
        SystemIrreducibilityAnalysis
            The analysis of the candidate system.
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
        """Return the cause-effect structure of one candidate system.

        Parameters
        ----------
        state : tuple
            The state of the substrate's units.
        subset : optional
            The units of the candidate system, by index or label. ``None``
            uses the whole substrate.
        formalism : str, mapping, or None, optional
            The version of IIT, selected as by :func:`pyphi.analyze`, for
            this call only. ``None`` uses the active configuration.
        **options
            The options of :meth:`pyphi.system.System.ces`. Any other name
            raises ``TypeError``.

        Returns
        -------
        CauseEffectStructure
            The cause-effect structure of the candidate system.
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
        """Return SIAs for every candidate system; see :func:`all_sias`.

        ``formalism`` selects the version of IIT for this call only, as on
        :func:`pyphi.analyze`.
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
        """Return SIAs with φₛ > 0; see :func:`irreducible_sias`.

        ``formalism`` selects the version of IIT for this call only, as on
        :func:`pyphi.analyze`.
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
    ) -> tuple[Any, ...]:
        """Return the substrate's complexes as
        :class:`~pyphi.models.complex.Complex` objects; see :func:`complexes`.

        ``formalism`` selects the version of IIT for this call only, as on
        :func:`pyphi.analyze`.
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
        """Return the maximal :class:`~pyphi.models.complex.Complex`; see
        :func:`maximal_complex`.

        ``formalism`` selects the version of IIT for this call only, as on
        :func:`pyphi.analyze`.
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
        """int: The number of nodes in the substrate."""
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
        """Return whether this substrate equals the other object.

        Substrates are equal if they have the same TPM dynamics and CM,
        independent of whether the TPM is stored over all units or only over
        each unit's parents. The transition probabilities are compared
        exactly, as their hash requires, so the same dynamics built by two
        routes (a state-by-state TPM and per-unit marginals, say) can differ
        in the last bits and compare unequal; compare their factors with
        :func:`numpy.allclose` to test equivalence.
        """
        return (
            isinstance(other, Substrate)
            and np.array_equal(self.cm, other.cm)
            and self._factored_tpm._same_dynamics(other._factored_tpm)
        )

    def __ne__(self, other: object) -> bool:
        return not self.__eq__(other)

    def __hash__(self) -> int:
        return hash((self._factored_tpm._canonical_dynamics_hash(), self._cm_hash))

    def to_networkx(self, connectivity: str = "inferred") -> Any:
        """Return a node-labeled :class:`networkx.DiGraph` of the substrate.

        By default edges are the TPM-inferred causal connectivity; pass
        ``connectivity="declared"`` to use the declared ``cm`` verbatim.
        Requires the ``visualize`` extra (networkx).
        """
        from pyphi import graph

        return graph.substrate_to_networkx(self, connectivity)

    @classmethod
    def from_networkx(
        cls, graph: Any, tpm: Any, *, unit_labels: Any = None
    ) -> Substrate:
        """Build a :class:`Substrate` from a networkx DiGraph topology and a TPM.

        The graph supplies connectivity and node order; ``tpm`` supplies the
        dynamics (required). A graph that omits an edge the TPM implies is
        rejected. Only the presence of an edge is read: edge attributes such
        as ``weight`` are ignored, so an edge of any weight (0 included) is a
        connection, and parallel edges of a multigraph count as one.
        """
        from pyphi import graph as graph_module

        return graph_module.substrate_from_networkx(graph, tpm, unit_labels=unit_labels)

    def to_graphml(self, path: str, connectivity: str = "inferred") -> None:
        """Write the substrate graph to a GraphML file (see :meth:`to_networkx`)."""
        from pyphi import graph

        graph.to_graphml(self, path, connectivity)

    def to_adjacency(self, connectivity: str = "inferred") -> Any:
        """Return the connectivity matrix as a node-labeled ``pandas.DataFrame``."""
        from pyphi import graph

        return graph.to_adjacency(self, connectivity)

    def to_dbn(self) -> Any:
        """Return the substrate's 2-timeslice DBN as a ``networkx.DiGraph``.

        Each node ``X`` becomes ``(X, 0)`` and ``(X, 1)``; inter-slice edges
        run ``(parent, 0) -> (child, 1)`` over the node's inferred parents, so
        the graph is acyclic. ``(X, 1)`` nodes carry ``cpd`` and ``parents``
        attributes. Requires the ``visualize`` extra (networkx).
        """
        from pyphi import graph

        return graph.substrate_to_dbn(self)

    def to_dbn_dict(self) -> dict:
        """Return the substrate's 2-timeslice DBN as a plain dict.

        Keys ``"variables"``, ``"edges"`` (inter-slice ``(parent, child)``),
        and ``"cpds"`` (label -> ``{"parents", "table"}``). Pure numpy; no
        networkx import.
        """
        from pyphi import graph

        return graph.substrate_to_dbn_dict(self)

    def _fixed_indices(self, fixed: Mapping[int | str, Any]) -> dict[int, int]:
        indices = self.unit_labels._ordered_indices(fixed.keys())
        return {
            i: _state_index(state, self.state_space[i], i)
            for i, state in zip(indices, fixed.values(), strict=True)
        }

    def intervene(self, clamp: Mapping[int | str, Any]) -> Substrate:
        """Replace the next-state distribution of each clamped unit by a point mass.

        Keys are unit names or indices. Values follow the state-label
        convention of System. The other units still respond to their inputs.
        Starting in a state satisfying the clamp gives the same transitions
        as applying the clamp at every step of a simulation.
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
        """Sever directed edges by uniformly averaging over their source states.

        Pass an iterable of (source, target) pairs, or two collections of units
        to sever every edge from the first collection to the second.
        Units can be specified by name or index.

        Parameters
        ----------
        edges : iterable of pairs, optional
            Directed edges to sever, such as ``[("A", "B"), (2, "C")]``.
        targets : iterable of units, optional
            Targets of the connections from every source.
        sources : iterable of units, optional
            Sources for the two-collection form. These can also be given as
            the first positional argument when ``targets`` is supplied.

        Returns
        -------
        Substrate
            A substrate with the affected factors averaged over the removed
            inputs and the corresponding connectivity entries zeroed.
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
        """Plot the state-by-state transition matrix in little-endian state order."""
        from pyphi.core.tpm.factored import _require_dense
        from pyphi.visualize import plot_tpm

        _require_dense((self.num_states, self.num_states), "state-by-state TPM")
        sizes = tuple(int(k) for k in self.tpm.alphabet_sizes)
        n = len(sizes)
        num_states = self.num_states
        # Vectorized state-by-state construction in little-endian state order.
        reverse = tuple(reversed(range(n)))
        matrix = np.ones((num_states, 1))
        for i, size in enumerate(sizes):
            per_state = (
                np.broadcast_to(self.tpm.factor(i), (*sizes, size))
                .transpose(*reverse, n)
                .reshape(num_states, size)
            )
            matrix = (per_state[:, :, None] * matrix[:, None, :]).reshape(num_states, -1)
        if "states" not in kwargs:
            kwargs["states"] = [
                str(tuple(self.state_space[i][value] for i, value in enumerate(state)))
                for state in utils.all_states(sizes)
            ]
        return plot_tpm(matrix, **kwargs)

    def inactivate(self, fixed: Mapping[int | str, Any]) -> Substrate:
        """Return a copy with the given units frozen in a state.

        Each unit in ``fixed`` (by index or label) is conditioned into every
        other unit's transition factor at the given state, so it has no
        counterfactual states and cannot be intervened upon. Node labels
        are preserved. Inputs from a frozen unit become fixed biases, and
        its row of the connectivity matrix is cleared.

        Albantakis et al. (2023, Fig 7) distinguish an *inactive* unit, in
        its OFF state and still contributing distinctions and relations,
        from an *inactivated* one, whose cause-effect power is abolished
        (Fig 7C): the complex that contained it shrinks. Inactivation is
        also distinct from holding a unit as a background condition of a
        candidate system: a background unit is causally marginalized, held
        at its current state for effects and with its past states weighted
        by their probability given the current state for causes (2023,
        Eqs. 3-4); an inactivated unit has no alternative states.

        Parameters
        ----------
        fixed : mapping
            Units (indices or labels) mapped to their fixed state values,
            using the same alphabets as System.

        Returns
        -------
        Substrate

        Raises
        ------
        ValueError
            If a unit index is out of range or a state is outside the unit's
            alphabet.

        Examples
        --------
        >>> from pyphi import examples
        >>> lesioned = examples.iit4_2023_fig7_substrate().inactivate({"E": 0})
        >>> lesioned.size
        5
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
        """Simulate a state trajectory directly from this substrate's dynamics.

        Delegates to :func:`pyphi.dynamics.simulate`, sampling each step in
        ``O(N)`` from the factored TPM without materializing the joint TPM.
        ``initial_state`` and ``clamp`` accept unit labels and state labels;
        returned states are positional index tuples. They can be passed
        directly to ``analyze_trajectory`` and ``sweep``. If you convert them
        to plain tuples or lists, use ``state_from_indices`` to restore their
        meaning when state labels are integers.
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


def irreducible_purviews(
    cm: ConnectivityMatrix,
    direction: Direction,
    mechanism: Mechanism,
    purviews: Iterable[Purview],
) -> list[Purview]:
    """Return all purviews which are irreducible for the mechanism.

    Parameters
    ----------
    cm : numpy.ndarray
        An N × N connectivity matrix.
    direction : Direction
        ``CAUSE`` or ``EFFECT``.
    mechanism : tuple[int, ...]
        The mechanism in question.
    purviews : Iterable[tuple[int, ...]]
        The purviews to check.

    Returns
    -------
    list[tuple[int, ...]]
        All purviews in ``purviews`` which are not reducible over
        ``mechanism``.

    Raises
    ------
    ValueError
        If ``direction`` is invalid.
    """

    rows, bits = connectivity._cm_masks(cm)

    def reducible(purview: Purview) -> bool:
        """Return ``True`` if purview is trivially reducible."""
        _from, to = direction.order(mechanism, purview)
        return connectivity._block_reducible_masks(rows, bits, _from, to)

    # TODO: use generator?
    return [purview for purview in purviews if not reducible(purview)]


# ============================================================================
# Substrate-level system iteration (formalism-agnostic)
# ============================================================================
#
# These helpers walk the powerset of node subsets and yield System (alias
# for System) instances. They don't depend on a specific formalism;
# IIT 3.0's ``all_complexes`` and IIT 4.0's ``all_complexes`` both consume
# them.


def reachable_systems(
    substrate: Substrate,
    state: tuple[Any, ...],
    *,
    subset: Iterable[int | str] | None = None,
    **system_options: Any,
) -> Any:
    """Generate every system over a subset of units whose state is reachable.

    Parameters
    ----------
    substrate : Substrate
        The substrate.
    state : tuple
        The state of the substrate's units.
    subset : optional
        The units whose nonempty subsets are generated, by index or label.
        ``None`` uses every unit.
    **system_options
        Keyword arguments of :class:`~pyphi.system.System`.

    Yields
    ------
    System
        One system per nonempty subset whose state is reachable, largest
        first.
    """
    import contextlib

    from pyphi import exceptions
    from pyphi.system import System

    validate.is_substrate(substrate)
    indices = (
        substrate.unit_indices
        if subset is None
        else substrate.unit_labels.coerce_to_indices(subset)
    )
    # Return systems largest to smallest to optimize parallel
    # resource usage.
    state = _coerce_state_to_indices(state, substrate.state_space)
    for units in utils.powerset(indices, nonempty=True, reverse=True):
        with contextlib.suppress(exceptions.StateUnreachableError):
            yield System(substrate, state, subset=units, **system_options)


def systems(substrate: Substrate, state: tuple[Any, ...], **kwargs: Any) -> Any:
    """Return a generator of all **possible** systems of a substrate.

    .. note::
        Does not return systems that are in an impossible state (after
        conditioning the system TPM on the state of the other nodes).
    """
    return reachable_systems(substrate, state, **kwargs)


def possible_complexes(
    substrate: Substrate, state: tuple[Any, ...], **kwargs: Any
) -> Any:
    """Return a generator of systems of a substrate that could be a complex.

    The powerset of nodes that have at least one input and one output. Nodes
    with no inputs or no outputs cannot be part of a main complex because
    they have no causal link with the rest of the system.
    """
    return reachable_systems(
        substrate, state, subset=substrate.causally_significant_units, **kwargs
    )


# ============================================================================
# Substrate-level analysis (formalism-agnostic)
# ============================================================================
#
# The per-candidate SIA computation is the only formalism-specific step;
# iteration, filtering, and condensation are identical across IIT 3.0 and
# IIT 4.0. These functions resolve the active formalism once at the call
# site (avoiding per-subprocess config-mismatch hazards under parallel
# map_reduce) and then map it over the candidate iterator.


def _resolved_sia() -> tuple[Any, dict[str, Any]]:
    """Select the registered evaluator once for all candidates.

    Workers receive the active configuration. The evaluator also checks
    the background convention pinned by each individual candidate.
    """
    from pyphi.conf import config
    from pyphi.formalism import FORMALISM_REGISTRY

    formalism = FORMALISM_REGISTRY[config.formalism.iit.version]
    return formalism.evaluate_system, {"progress": False}


def _candidate_systems(
    substrate: Substrate, state: tuple[Any, ...], candidates: Iterable[Any]
) -> dict[UnitIndices, System]:
    """The candidate systems ``candidates`` names, each a subset of units or a
    :class:`~pyphi.system.System` of ``substrate`` in ``state``.

    Candidates that name the same units, however they are spelled, are kept
    once, at their first occurrence: two copies of one system would tie with
    each other in the exclusion cascade and exclude each other. A flat
    sequence of indices or labels, such as ``(0, 1)`` or ``("A", "B")``, is
    one candidate, as in :func:`pyphi.sweep`.
    """
    from pyphi.system import System

    if isinstance(candidates, str):
        raise TypeError(
            "candidates is a collection of subsets, such as [(0, 1), ('A', 'C')]; "
            f"got the string {candidates!r}"
        )
    candidates = list(candidates)
    if candidates and not any(
        isinstance(c, System) or _is_sequence(c) for c in candidates
    ):
        candidates = [candidates]
    coerced = _coerce_state_to_indices(state, substrate.state_space)
    systems: dict[UnitIndices, System] = {}
    for candidate in candidates:
        if isinstance(candidate, System):
            if candidate.state != coerced or (
                candidate.substrate is not substrate and candidate.substrate != substrate
            ):
                raise ValueError(
                    f"candidate system {candidate.unit_indices} in state "
                    f"{candidate.state} is not a system of this substrate in "
                    f"state {tuple(state)}; give candidates as subsets of units"
                )
            candidate._recheck_state()
            units = candidate.unit_indices
        else:
            units = substrate.unit_labels.coerce_to_indices(candidate)
        if units in systems:
            continue
        systems[units] = (
            candidate
            if isinstance(candidate, System)
            else System(substrate, coerced, subset=units)
        )
    return systems


def all_sias(
    substrate: Substrate,
    state: tuple[Any, ...],
    *,
    candidates: Iterable[Any] | None = None,
    formalism: Any = None,
    parallel: bool | None = None,
    progress: bool | None = None,
) -> list[Any]:
    """Return SIAs for every candidate system of the substrate.

    Includes reducible (φₛ = 0) candidates. ``candidates`` gives the
    candidate systems, each as a subset of units (node indices or labels)
    or as a :class:`~pyphi.system.System` of this substrate in ``state``;
    candidates that name the same units, such as ``(0, 1)``, ``(1, 0)`` and
    ``("A", "B")``, are evaluated once, at their first occurrence.
    A supplied system keeps its partition and background settings.
    The default is :func:`possible_complexes`, which skips subsets
    containing nodes that lack either inputs or outputs in the substrate —
    a mathematically safe optimization, since such candidates are not
    strongly connected and have φₛ = 0.

    ``formalism`` selects the version of IIT for this call only, as on
    :func:`pyphi.analyze`. ``parallel`` and ``progress`` govern the
    evaluation of the candidates; ``None`` defers to
    ``config.infrastructure.parallel_complex_evaluation``. Each candidate's
    own analysis runs without a progress bar.
    """
    from pyphi.conf import presets

    with presets.use(formalism):
        results, _ = _evaluate_candidates(
            substrate, state, candidates, parallel=parallel, progress=progress
        )
        return results


def _evaluate_candidates(
    substrate: Substrate,
    state: tuple[Any, ...],
    candidates: Iterable[Any] | None,
    *,
    parallel: bool | None,
    progress: bool | None,
) -> tuple[list[Any], dict[UnitIndices, System]]:
    """Return ordered SIAs and the explicit systems needed for tie-breaking.

    Rebuilding a supplied system from its indices loses its partition and
    pinned background. The default powerset stays lazy and needs no lookup.
    """
    from pyphi import conf
    from pyphi.conf import config
    from pyphi.parallel import map_reduce

    explicit = (
        {} if candidates is None else _candidate_systems(substrate, state, candidates)
    )
    iterable = (
        possible_complexes(substrate, state) if candidates is None else explicit.values()
    )
    sia_fn, map_kwargs = _resolved_sia()
    overrides = {
        name: value
        for name, value in (("parallel", parallel), ("progress", progress))
        if value is not None
    }
    pkwargs = conf.parallel_kwargs(
        config.infrastructure.parallel_complex_evaluation, **overrides
    )
    # The exclusion cascade resolves tiers in input order.
    pkwargs["ordered"] = True
    result = map_reduce(
        sia_fn,
        iterable,
        total=2 ** len(substrate) - 1 if candidates is None else len(explicit),
        map_kwargs=map_kwargs,
        desc="Evaluating complexes",
        **pkwargs,
    )
    assert result is not None
    return result, explicit


def irreducible_sias(
    substrate: Substrate,
    state: tuple[Any, ...],
    *,
    candidates: Iterable[Any] | None = None,
    formalism: Any = None,
    parallel: bool | None = None,
    progress: bool | None = None,
) -> list[Any]:
    """Return candidate SIAs with φₛ > 0.

    These are *not* complexes — overlapping candidates may both appear in
    the returned list. The complexes (a subset satisfying exclusion) are
    obtained from :func:`complexes`. The arguments are as in
    :func:`all_sias`.
    """
    return list(
        filter(
            None,
            all_sias(
                substrate,
                state,
                candidates=candidates,
                formalism=formalism,
                parallel=parallel,
                progress=progress,
            ),
        )
    )


def complexes(
    substrate: Substrate,
    state: tuple[Any, ...],
    *,
    candidates: Iterable[Any] | None = None,
    formalism: Any = None,
    parallel: bool | None = None,
    progress: bool | None = None,
) -> tuple[Any, ...]:
    """Return the complexes of the substrate in its current state.

    Complexes are found by recursive exclusion: accept the candidate with the
    highest φₛ, exclude every candidate that overlaps it, and repeat on the
    candidates that remain. A candidate that an accepted complex has excluded
    takes no further part, so a complex can overlap a candidate with higher
    φₛ when another complex excluded that candidate. The returned tuple is
    non-overlapping, ordered by φₛ descending. The arguments are as in
    :func:`all_sias`.

    The search walks SIAs in descending φₛ tiers and groups survivors into
    overlap cliques per tier. Each multi-candidate clique escalates to the
    Composition cascade (maximum Φ), and ties at Composition fail the
    exclusion postulate. The Φ comparison reuses each candidate's SIA
    and any partition or background settings on the supplied system.

    Notes
    -----
    For results computed under an earlier version of IIT (see
    :doc:`/howto/earlier-versions`): IIT 3.0 provides no paper-canonical
    system-level tie-break, so under it multi-candidate cliques are skipped
    as indeterminate and the tier walk continues to the next group.
    """
    from pyphi import validate
    from pyphi.conf import presets
    from pyphi.models.complex import Complex
    from pyphi.system import System

    with presets.use(formalism):
        analyses, explicit = _evaluate_candidates(
            substrate, state, candidates, parallel=parallel, progress=progress
        )

        def _as_candidate(sia: Any) -> Candidate:
            indices = tuple(_sia_unit_indices(sia) or ())
            supplied = explicit.get(indices)

            def system() -> System:
                if supplied is not None:
                    return supplied
                return System(substrate, state, subset=indices)

            return Candidate(
                footprint=frozenset(indices),
                phi=float(sia.phi),
                sia_provider=lambda: sia,
                system_provider=system,
                compute_big_phi=lambda candidate: float(candidate.ces(sia=sia).big_phi),
            )

        cascade_candidates = [_as_candidate(sia) for sia in analyses if sia]
        # Release reducible systems and SIAs before building any structures.
        del analyses
        explicit.clear()
        if not cascade_candidates:
            return ()
        cascade = (
            iit3_exclusion_cascade
            if _config_iit_version() == "IIT_3_0"
            else exclusion_cascade
        )
        outcome = cascade(cascade_candidates)
        if not outcome.accepted:
            return ()

        records = exclusion_records(outcome.accepted, cascade_candidates)
        result = tuple(
            Complex(
                sia=cand.sia_provider(),
                substrate=substrate,
                is_maximal=(i == 0),
                excluded=records[tuple(sorted(cand.footprint))],
            )
            for i, cand in enumerate(outcome.accepted)
        )
        validate.non_overlapping(result)
        return result


def maximal_complex(
    substrate: Substrate,
    state: tuple[Any, ...],
    *,
    candidates: Iterable[Any] | None = None,
    formalism: Any = None,
    parallel: bool | None = None,
    progress: bool | None = None,
) -> Any:
    """Return the complex with maximum φₛ over the substrate.

    Equivalent to the first element of :func:`complexes`; the arguments are
    as in :func:`all_sias`. Returns a
    null-object :class:`~pyphi.models.complex.Complex` (falsy, with empty
    units) when no irreducible candidate exists.
    """
    from pyphi.conf import presets
    from pyphi.models.complex import Complex
    from pyphi.system import System

    with presets.use(formalism):
        found = complexes(
            substrate,
            state,
            candidates=candidates,
            parallel=parallel,
            progress=progress,
        )
        if found:
            return found[0]
        # No irreducible candidate; return a null-object Complex over the empty
        # system (falsy, with empty units).
        from pyphi.conf import config as _config

        empty = System(substrate, state, subset=())
        if _config.formalism.iit.version == "IIT_3_0":
            from pyphi.models.sia import _null_sia

            null_sia = _null_sia(empty)
        else:
            from pyphi.formalism.iit4 import NullSystemIrreducibilityAnalysis

            null_sia = NullSystemIrreducibilityAnalysis()
        return Complex(sia=null_sia, substrate=substrate, is_maximal=True, excluded=())
