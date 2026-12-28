# substrate.py
"""The substrate: a network of units and their transition probabilities.

Every analysis starts from a :class:`Substrate`. Its method
:meth:`~Substrate.complexes` finds the systems that are complexes.
:func:`possible_complexes` gives the systems that this method compares.
"""

from __future__ import annotations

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

from . import _substrate_search
from . import connectivity
from . import convert
from . import graph as _graph
from . import utils
from . import validate
from ._substrate_search import possible_complexes
from ._substrate_search import reachable_systems
from .conf import config
from .conf import presets
from .conf import reject_unknown_kwargs
from .core.tpm import _display
from .core.tpm._dataframe import in_standard_order
from .core.tpm._dataframe import is_dataframe
from .core.tpm.factored import MULTIVALUED_FORMS
from .core.tpm.factored import FactoredTPM
from .core.tpm.factored import StateSpace
from .core.tpm.factored import checked_state_by_state
from .core.tpm.joint import JointTPM
from .core.unit import Unit
from .direction import Direction
from .display import HIGH
from .display import LOW
from .display import Description
from .display import Displayable
from .display import Row
from .display import Section
from .labels import UnitLabels
from .models.pandas import ToPandasMixin
from .serializable import Serializable
from .types import ConnectivityMatrix
from .types import Mechanism
from .types import Purview
from .types import UnitIndices

if TYPE_CHECKING:
    from .models.complex import Complex
    from .models.complex import Complexes


def _alphabet_to_state_space(alphabet: int | Sequence[int]) -> StateSpace:
    """Return the list of integer states for each unit, given their number."""
    sizes = np.asarray(alphabet).tolist()
    per_unit = isinstance(sizes, list)
    if not all(isinstance(k, int) and k >= 2 for k in (sizes if per_unit else [sizes])):
        raise ValueError(
            "alphabet must be an integer >= 2, or one such integer per "
            f"unit; got {alphabet!r}"
        )
    return tuple(tuple(range(k)) for k in sizes) if per_unit else tuple(range(sizes))


def _reject_unknown_options(caller: str, method: Any, options: dict[str, Any]) -> None:
    """Raise ``TypeError`` for an option that ``method`` does not take."""
    names = inspect.signature(method).parameters.keys() - {"self", "formalism"}
    reject_unknown_kwargs(caller, options, [*names, "subset"])


# What to use instead of the attributes that a network had in earlier versions of PyPhi.
_REPLACEMENTS = {
    "connectivity_matrix": "cm",
    "node_indices": "unit_indices",
    "node_labels": "unit_labels",
}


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
        are accepted too. A pandas table is read by the names of its rows and columns,
        in any order (see :ref:`tables-from-pandas`). See :doc:`/conventions`.
    cm : array_like, optional
        The connectivity matrix, as a check. ``cm[i][j]`` is 1 if unit ``i`` is an input
        to unit ``j``, and 0 if not. PyPhi finds the connections in the probabilities, so
        :attr:`cm` and all results are the same without this argument. A connection that
        is missing here is an error, and an additional one is ignored.
    unit_labels : Sequence of str, optional
        A name for each unit. By default, ``u0``, ``u1`` and so on.
    marginals : Sequence of array_like or FactoredTPM, optional
        The transition probabilities of each unit separately, instead of ``tpm``. Each
        array has one axis for each unit's current state and a last axis for the unit's
        next state. :meth:`from_factors` takes smaller arrays, over the inputs only.
    state_space : Sequence, optional
        The names of each unit's states, as strings, such as ``("OFF", "ON")``. A single
        sequence applies to all units. By default, the states are 0, 1 and so on.
    alphabet : int or Sequence of int, optional
        The number of states of the units, or of each unit, instead of ``state_space``.
        The states are then 0, 1, 2 and so on.

    Raises
    ------
    ValueError
        If the array has an invalid shape or contains values that are not
        probabilities, if the names in a pandas table don't fit, or if ``cm`` lacks a
        connection that the probabilities imply.
    ~pyphi.exceptions.ConditionallyDependentError
        If the units' next states depend on each other, given the current state. See
        :doc:`/theory/conditional-independence`.

    See Also
    --------
    from_factors : For large networks in which each unit has few inputs.
    pyphi.substrate_generator : Substrates from connection weights or logic gates.
    pyphi.inference.estimate_substrate : A substrate estimated from recorded data.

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
    >>> substrate = pyphi.Substrate(tpm, unit_labels=("A", "B"))
    >>> substrate.cm.tolist()
    [[0, 1], [1, 0]]
    >>> round(pyphi.analyze(substrate, (0, 0)).phi, 4)
    0.304
    """

    def __init__(
        self,
        tpm: ArrayLike | FactoredTPM | None = None,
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

        if is_dataframe(tpm):
            tpm, unit_labels = in_standard_order(tpm, unit_labels)
        if isinstance(tpm, FactoredTPM):
            marginals = tpm
        if isinstance(marginals, FactoredTPM):
            if state_space is not None:
                raise ValueError("a FactoredTPM already defines its state_space")
            if unit_labels is None:
                unit_labels = marginals.unit_labels
            table = marginals
        elif marginals is not None:
            table = FactoredTPM(factors=marginals, state_space=state_space)
        else:
            table = FactoredTPM.from_joint(
                self._coerce_joint_array(tpm), state_space=state_space
            )

        self._unit_indices = tuple(range(table.n_units))
        self._unit_labels = UnitLabels(unit_labels, self._unit_indices)
        # Only the inputs that have an effect count, whatever the form of the TPM.
        table = table._essential()._with_labels(tuple(self._unit_labels))
        self._factored_tpm = table if cm is None else self._checked_against(cm, table)
        self._cm = utils.np_immutable(self._factored_tpm.parents_cm())

    @staticmethod
    def _checked_against(cm: ArrayLike, tpm: FactoredTPM) -> FactoredTPM:
        """Check a connectivity matrix, and return the TPM without what it omits.

        An omitted connection is an error, unless ``validate_connectivity`` is off. In
        that case, the states of the input are averaged over.
        """
        cm = np.asarray(cm)
        validate.connectivity_matrix(cm, tpm.n_units)
        if config.infrastructure.validate_connectivity:
            validate.connectivity(cm, tpm)
            return tpm
        omitted = (tpm.parents_cm() == 1) & (cm == 0)
        return tpm._without_inputs(
            [np.flatnonzero(column).tolist() for column in omitted.T]
        )._essential()

    @staticmethod
    def _coerce_joint_array(tpm: ArrayLike | None) -> NDArray[np.float64]:
        """Return the transition probabilities as an array with one axis for each unit.

        All forms of ``tpm`` that :class:`Substrate` accepts are converted. The values
        are checked later, when the :class:`~pyphi.core.tpm.factored.FactoredTPM` is
        created.
        """
        try:
            arr = np.asarray(tpm, dtype=np.float64)
        except (TypeError, ValueError) as error:
            raise ValueError(f"tpm is not an array of probabilities: {error}") from None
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
        # TPM over the wrong number of units.
        if arr.ndim == 2 and arr.shape[0] != arr.shape[1]:
            rows, n = arr.shape
            if n == 2**rows:
                raise ValueError(
                    f"cannot interpret a TPM with shape {arr.shape}: it has a row for "
                    "each unit and a column for each state. Give its transpose, with a "
                    "row for each state."
                )
            if rows != 2**n:
                raise ValueError(
                    f"cannot interpret a TPM with shape {arr.shape} as a 2-D "
                    f"state-by-unit TPM: expected 2**{n} = {2**n} rows for "
                    f"{n} (binary) units. {MULTIVALUED_FORMS}"
                )
        if arr.ndim == 2 and arr.shape[0] == arr.shape[1]:
            # State-by-state → state-by-unit silently drops any conditional
            # dependence between units; reject dependent TPMs unless opted out.
            n_states = int(arr.shape[0])
            if n_states < 2 or n_states & (n_states - 1):
                raise ValueError(
                    f"a state-by-state TPM with {n_states} states cannot describe "
                    "binary units, which need 2**n states for n units. "
                    f"{MULTIVALUED_FORMS}"
                )
            return convert._binary_marginals(
                checked_state_by_state(arr),
                check_independence=config.infrastructure.validate_conditional_independence,
            )
        try:
            return convert.to_multidimensional(arr)
        except ValueError as error:
            raise ValueError(
                f"cannot interpret a TPM with shape {arr.shape}: accepted "
                "forms are multidimensional state-by-unit (2, ..., 2, n), "
                "2-D state-by-unit (2**n, n), square state-by-state "
                f"(S, S). {MULTIVALUED_FORMS}"
            ) from error

    @property
    def tpm(self) -> FactoredTPM:
        """The transition probabilities, stored separately for each unit.

        For binary units, ``numpy.asarray(substrate.tpm)`` gives the table with one row
        for each state and one column for each unit. :meth:`joint_tpm` gives the array
        with one axis for each unit. The table of one unit,
        ``substrate.tpm.factor(i)``, varies only with the units that have an effect on
        it.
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
            The connectivity matrix, as a check, as for :class:`Substrate`.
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
        cm, state_space, alphabet, unit_labels : optional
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

    @property
    def cm(self) -> ConnectivityMatrix:
        """The connectivity matrix.

        Entry ``[i, j]`` is 1 if unit ``i`` is an input to unit ``j``, and 0 if not. A
        unit is an input to another if the probabilities of the other's next state depend
        on its current state. The array is read-only.
        """
        return self._cm

    @cached_property
    def _fingerprint(self) -> bytes:
        """A hash of everything that :meth:`__eq__` compares.

        It does not include any labels.
        """
        return self._factored_tpm._fingerprint()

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
    ) -> tuple[Purview, ...]:
        """Return the candidates for the purview of a mechanism's cause or effect.

        These are the sets of units that are connected with the mechanism, apart from
        those whose connections with it fall into separate groups, which makes φ zero.
        A purview with any other unit can't have a larger φ than without it.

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
        tuple[tuple[int, ...], ...]
            The purviews, as unit indices, ordered by size.
        """
        mechanism = self.unit_labels.coerce_to_indices(mechanism)
        units = connectivity.reachable_units(
            self.cm, direction, mechanism, self.unit_indices
        )
        irreducible = connectivity.irreducibility_test(self.cm, direction, mechanism)
        return tuple(filter(irreducible, utils.powerset(units, max_size=max_order)))

    # ---- analysis ----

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
        candidates : Iterable, optional
            The systems to evaluate. Each is a set of units, by index or label, or a
            :class:`~pyphi.system.System` of this substrate in this state, which keeps
            its partition and background conditioning. Those with the same units are
            evaluated once. By default, all systems are evaluated, up to 2ⁿ − 1 for n
            units, except for some that must have φₛ = 0.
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

        Raises
        ------
        ~pyphi.exceptions.StateUnreachableError
            If no previous state of the substrate can lead to ``state``.
        """
        return _substrate_search.all_sias(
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
        return _substrate_search.irreducible_sias(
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
    ) -> Complexes:
        """Find the complexes of the substrate in a state.

        The system with the largest φₛ is a complex. All systems that share units with
        it are excluded, and the rule is applied again to the rest (Albantakis et al.
        2023, Eq. 25). The complexes therefore do not overlap.

        Parameters
        ----------
        state : Sequence
            The current state of every unit, in order.
        candidates, formalism, parallel, progress : optional
            As for :meth:`all_sias`.

        Returns
        -------
        Complexes
            A tuple of the complexes, from the largest φₛ to the smallest. It is empty if
            no system has φₛ > 0. The ``excluded`` attribute of each complex lists the
            systems that overlap it. The ``ties`` attribute of the tuple lists systems
            that share units and tied, so that none of them is a complex.

        Raises
        ------
        ~pyphi.exceptions.StateUnreachableError
            If no previous state of the substrate can lead to ``state``.

        Notes
        -----
        If systems that share units tie for the largest φₛ, the one with the largest Φ
        is the complex, which requires computing their cause-effect structures. If Φ
        also ties, none of them is a complex. IIT 3.0 has no rule for ties, so there
        none of the tied systems is a complex.

        Up to 2ⁿ − 1 systems are analyzed for n units. Give ``candidates`` to consider
        fewer. The result then depends on which ones you give.

        Examples
        --------
        >>> import pyphi
        >>> substrate = pyphi.examples.iit4_2023_fig1a_substrate()
        >>> for found in substrate.complexes((0, 1, 1)):
        ...     print(found.unit_indices, round(found.phi, 4))
        (2,) 0.2122
        (0, 1) 0.0405
        """
        return _substrate_search.complexes(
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
    ) -> Complex:
        """Find the complex with the largest φₛ in a state.

        This is the first of :meth:`complexes`, and takes as long to compute.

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
        return _substrate_search.maximal_complex(
            self,
            state,
            candidates=candidates,
            formalism=formalism,
            parallel=parallel,
            progress=progress,
        )

    if not TYPE_CHECKING:  # so that type checkers report other names

        def __getattr__(self, name: str) -> Any:
            # Called only when normal attribute lookup fails.
            return utils.missing_attribute(self, name, _REPLACEMENTS)

    def __len__(self) -> int:
        """The number of units."""
        return self.tpm.shape[-1]

    def _to_pandas(self):
        return self.factored_tpm.to_pandas()

    def _describe(self, verbosity: int) -> Description:
        units = _display.format_units(self.unit_labels, self.unit_indices)
        edges = int(np.count_nonzero(self.cm))
        compact = f"Substrate({units}, edges={edges})"
        if verbosity == LOW:
            return Description(title="Substrate", compact=compact)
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
            possible = self.size * self.size
            conn_rows = (
                Row("Edges", f"{edges} / {possible} ({100 * edges / possible:.1f}%)"),
            )
        sections = [
            Section(
                rows=(
                    Row("Units", units),
                    Row("State space", state_space),
                )
            ),
            Section(
                label="Connectivity",
                rows=conn_rows,
                body=(_display.connectivity_grid(self.unit_labels, self.cm),),
            ),
        ]
        if verbosity >= HIGH:  # the embedded TPM grid is the heavy part
            sections.append(Section(label="TPM", body=self.tpm.grid_section().body))
        return Description(
            title="Substrate",
            subtitle=f"{self.size} units · {units}",
            sections=tuple(sections),
            compact=compact,
        )

    def __eq__(self, other: object) -> bool:
        """Return whether another substrate has the same transition probabilities.

        Labels are ignored. The probabilities are compared exactly, so two substrates
        that were built in different ways can be unequal because of rounding.
        """
        return isinstance(other, Substrate) and self.tpm == other.tpm

    def __setstate__(self, state: dict[str, Any]) -> None:
        """Restore the substrate, with a connectivity matrix that cannot be changed."""
        self.__dict__.update(state)
        utils.np_immutable(self._cm)

    def __hash__(self) -> int:
        return hash(self.tpm)

    def to_networkx(self) -> Any:
        """Return the connections as a NetworkX graph with the unit labels as nodes.

        This needs the ``visualize`` extra.

        Returns
        -------
        networkx.DiGraph
            The graph.
        """
        return _graph.substrate_to_networkx(self)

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
        return _graph.substrate_from_networkx(graph, tpm, unit_labels=unit_labels)

    def to_graphml(self, path: str) -> None:
        """Write the connections to a GraphML file, which many graph programs can read.

        This needs the ``visualize`` extra.

        Parameters
        ----------
        path : str
            The file to write.
        """
        _graph.to_graphml(self, path)

    def to_adjacency(self) -> Any:
        """Return the connections as a table with the unit labels.

        Returns
        -------
        pandas.DataFrame
            A table with 1 in row ``A`` and column ``B`` if unit A is an input to unit
            B.
        """
        return _graph.to_adjacency(self)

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
        return _graph.substrate_to_dbn(self)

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
        return _graph.substrate_to_dbn_dict(self)

    def _fixed_indices(self, fixed: Mapping[int | str, Any]) -> dict[int, int]:
        """Return units and the states to fix them in, as indices."""
        indices = self.unit_labels._ordered_indices(fixed.keys())
        return {
            i: validate._unit_state(state, self.state_space[i], i)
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
        for i, state in fixed.items():
            delta = np.zeros(len(self.state_space[i]))
            delta[state] = 1
            tables[i] = delta
            parents[i] = ()
        return type(self)(self.tpm._derive(tables, parents))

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
        cuts: list[set[int]] = [set() for _ in self.unit_indices]
        for edge in edges:
            if isinstance(edge, str):
                raise TypeError("each edge must be a (source, target) pair")
            source, target = edge
            (i,) = self.unit_labels.coerce_to_indices((source,))
            (j,) = self.unit_labels.coerce_to_indices((target,))
            cuts[j].add(i)
        return type(self)(self.tpm._without_inputs(cuts))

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

        return plot_tpm(self, **kwargs)

    def inactivate(self, fixed: Mapping[int | str, Any]) -> Substrate:
        """Return a copy in which some units are always in one state and have no effects.

        An inactivated unit has no connections. It stays in its state whatever the other
        units do, and they behave as if it had always been in that state. It therefore
        has no cause-effect power, and cannot be part of a complex.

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

        See Also
        --------
        intervene : Fix units in a state, but keep their effects on other units.

        Notes
        -----
        Analyze the changed substrate in a state that contains the fixed one. Any other
        state is an error, because no state of the network leads to it.

        An *inactivated* unit is not the same as an *inactive* one. An inactive unit is
        OFF, but could have been ON, so it can still contribute distinctions and
        relations. Albantakis et al. (2023), Fig. 7, compare the two.

        Examples
        --------
        After unit E is inactivated, it affects no unit, and no unit affects it:

        >>> import pyphi
        >>> substrate = pyphi.examples.iit4_2023_fig7_substrate()
        >>> inactivated = substrate.inactivate({"E": 0})
        >>> inactivated.cm[4].tolist(), inactivated.cm[:, 4].tolist()
        ([0, 0, 0, 0, 0], [0, 0, 0, 0, 0])
        """
        held = self.intervene(fixed)
        return type(self)(held.tpm.condition(self._fixed_indices(fixed)))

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
    "possible_complexes",
    "reachable_systems",
]


# ``help()`` and the documentation show these functions as part of this module.
for _function in (possible_complexes, reachable_systems):
    _function.__module__ = __name__
