"""The system: some units of a substrate, in a state.

A :class:`System` is what IIT analyzes. Its methods give the quantities of the analysis
one by one, from the probabilities that a mechanism specifies to the cause-effect
structure of the whole. To compute them all at once, use :func:`pyphi.analyze`.
"""

from __future__ import annotations

import hashlib
from collections.abc import Iterable
from collections.abc import Iterator
from collections.abc import Mapping
from collections.abc import Sequence
from contextlib import contextmanager
from dataclasses import KW_ONLY
from dataclasses import InitVar
from dataclasses import dataclass
from dataclasses import field
from dataclasses import fields
from dataclasses import replace
from functools import cached_property
from functools import wraps
from typing import TYPE_CHECKING
from typing import Any
from typing import Literal
from typing import Self
from typing import overload

import numpy as np

from pyphi import connectivity
from pyphi import utils
from pyphi import validate
from pyphi._units import coerce_units
from pyphi._units import unit_pair
from pyphi.conf._analysis import analysis_context
from pyphi.conf.formalism import _VALID_BACKGROUND_CONDITIONING
from pyphi.display import HIGH
from pyphi.display import LOW
from pyphi.display import Description
from pyphi.display import Displayable
from pyphi.display import Row
from pyphi.display import Section
from pyphi.models.pandas import ToPandasMixin
from pyphi.models.partitions import DirectedBipartition
from pyphi.models.partitions import NullCut
from pyphi.models.partitions import concise_partition
from pyphi.serializable import Serializable
from pyphi.substrate import Substrate
from pyphi.substrate import _coerce_state_to_indices

from .core.tpm.factored import FactoredTPM
from .core.tpm.factored import mean_axes_pairwise
from .core.tpm.marginalization import CauseMarginals
from .core.tpm.marginalization import _CauseTails
from .core.tpm.marginalization import _effect_marginal_factored
from .core.tpm.marginalization import cause_conditioned as _condition_cause
from .core.tpm.marginalization import cause_marginal as _marginalize_cause

if TYPE_CHECKING:
    from pyphi.core._unit_factors import _UnitFactors
    from pyphi.models.ces import CauseEffectStructure
    from pyphi.models.distinctions import Distinctions
    from pyphi.models.distinctions import ResolvedDistinctions
    from pyphi.types import UnitIndices


def _given(**options: Any) -> dict[str, Any]:
    """Return the options that are not None."""
    return {name: value for name, value in options.items() if value is not None}


# The options the mechanism-level MIP queries accept, besides the parallel
# options below.
_MIP_OPTIONS = ("partitions", "state", "mechanism_measure", "specification_measure")

# The parallel options the mechanism-level queries accept. The other options
# of :func:`pyphi.parallel.map_reduce` (reduce and short-circuit hooks) can
# change the result, so they are not part of the public signature.
_PARALLEL_OPTIONS = ("parallel", "progress", "chunksize", "sequential_threshold")


def _reject_unknown(caller: str, kwargs: Any, *names: str) -> None:
    """Raise an error for an option that the method does not have."""
    from pyphi.conf import reject_unknown_kwargs

    reject_unknown_kwargs(f"System.{caller}", kwargs, [*names, *_PARALLEL_OPTIONS])


def _mip_options(system: Any, kwargs: dict[str, Any]) -> dict[str, Any]:
    """Check the options of a search for a mechanism's minimum partition.

    The names of measures are replaced by the measures. A measure that the active
    version of IIT does not define raises
    :class:`~pyphi.formalism.base.MeasureNotCompatibleError`.
    """
    from pyphi.conf import config as _config
    from pyphi.formalism.base import FORMALISM_REGISTRY
    from pyphi.formalism.base import check_measure_compatible
    from pyphi.formalism.base import check_specification_measure_compatible
    from pyphi.measures.distribution import resolve_mechanism_measure
    from pyphi.models.state_specification import StateSpecification

    formalism = FORMALISM_REGISTRY[_config.formalism.iit.version]
    alphabet_sizes = system.substrate.factored_tpm.alphabet_sizes
    for name, resolve, check in (
        (
            "mechanism_measure",
            lambda m: resolve_mechanism_measure(m, alphabet_sizes),
            check_measure_compatible,
        ),
        (
            "specification_measure",
            resolve_mechanism_measure,
            check_specification_measure_compatible,
        ),
    ):
        if kwargs.get(name) is None:
            continue
        measure = _resolve_measure(name, kwargs[name], resolve)
        measure_name = getattr(measure, "name", None)
        if measure_name is not None:
            check(formalism, measure_name)
        kwargs[name] = measure
    state = kwargs.get("state")
    if state is not None and not isinstance(state, StateSpecification):
        raise TypeError(
            "state must be a specified state (a StateSpecification, such as a "
            "MIP's specified_state); got "
            f"{type(state).__name__} {state!r}"
        )
    return kwargs


def _resolve_measure(argument: str, measure: Any, resolve: Any) -> Any:
    """Return the measure for a name, or the measure itself if one is given."""
    if measure is None or (callable(measure) and hasattr(measure, "name")):
        return measure
    if isinstance(measure, str):
        return resolve(measure)
    raise TypeError(
        f"{argument} must be a measure name or a measure returned by "
        f"{resolve.__name__}(); got {type(measure).__name__}"
    )


# Attributes of the 1.x and IIT 4.0-branch ``Subsystem`` that 2.0 renamed on
# ``System``.
_RENAMED_ATTRIBUTES = {
    "concept": "distinction",
    "null_concept": "null_distinction",
    "apply_cut": "apply_partition",
    "cut": "partition",
    "network": "substrate",
    "cause_tpm": "cause_marginal",
    "effect_tpm": "effect_marginal",
    "proper_cause_tpm": "proper_cause_marginal",
    "proper_effect_tpm": "proper_effect_marginal",
    "nodes": "units",
    "node_labels": "unit_labels",
    "node_indices": "unit_indices",
    "indices2nodes": "indices2units",
}


@dataclass(frozen=True, eq=False, repr=False)
class System(Displayable, ToPandasMixin, Serializable):
    """A set of units of a substrate, in a state.

    To analyze a system, call :func:`pyphi.analyze` with the substrate, the state and
    the units. Create a ``System`` to compute single quantities, such as the cause of
    one mechanism, or to evaluate your own partitions.

    Units can be given as indices or labels in every method, and mechanisms and purviews
    as tuples of them.

    Parameters
    ----------
    substrate : Substrate
        The network that the units belong to.
    state : Sequence
        The current state of every unit of the *substrate*, in order. If the substrate
        has custom state labels, use the labels.
    subset : Sequence of int or str, optional
        The units of the system. By default, all units of the substrate. The other
        units are the *background*.
    partition : DirectedBipartition, optional
        A partition that cuts connections between the system's units. By default, no
        connection is cut. :meth:`apply_partition` returns the system with a partition.
    external_indices : Sequence of int, optional
        The background units, if they are not simply the units outside the system. Only
        needed for special cases, such as actual causation.
    background_conditioning : str, optional
        How the previous states of the background units are treated when computing
        causes. By default, the option ``config.formalism.iit.background_conditioning``
        decides when a result is computed.
    background_state : Sequence, optional
        The state of every unit of the substrate that the background is held in, if it
        differs from ``state``. Only needed for actual causation.

    Attributes
    ----------
    unit_indices : tuple[int, ...]
        The indices of the system's units, in ascending order.
    state : tuple[int, ...]
        The state of the substrate, as the position of each unit's state in its list of
        states. For binary units, this is 0 or 1.

    Raises
    ------
    ~pyphi.exceptions.StateUnreachableError
        If no previous state of the substrate can lead to ``state``. The option
        ``config.infrastructure.validate_system_states`` turns this check off.

    Notes
    -----
    Systems cannot be changed after they are created. Two systems are equal if they have
    the same transition probabilities, connections, state, units and partition.

    **Version of IIT.** Every method follows the settings, which select IIT 4.0 (2026) by
    default. :meth:`sia`, :meth:`ces`, :meth:`distinctions` and :meth:`all_distinctions`
    also have an argument for another version, ``formalism``. For the other methods,
    change the settings, as in the last example.

    Examples
    --------
    >>> import pyphi
    >>> substrate = pyphi.examples.iit4_2023_fig1a_substrate()
    >>> system = pyphi.System(substrate, (0, 1, 1), subset=("A", "B"))

    The probability that B will be OFF and ON, given that A is OFF:

    >>> system.effect_repertoire(("A",), ("B",)).squeeze().round(3)
    array([0.997, 0.003])

    What A specifies irreducibly, as its cause and its effect:

    >>> distinction = system.distinction(("A",))
    >>> round(distinction.phi, 4)
    0.3327

    The same under IIT 3.0:

    >>> with pyphi.config.override(**pyphi.iit3):
    ...     distinction = system.distinction(("A",))
    >>> round(distinction.phi, 4)
    0.2059
    """

    substrate: Substrate
    state: tuple[Any, ...]
    _: KW_ONLY
    subset: InitVar[Iterable[int | str] | None] = None
    # ``None`` defaults are replaced in ``__post_init__``.
    partition: DirectedBipartition = field(default=None)  # pyright: ignore[reportAssignmentType]
    external_indices: tuple[int, ...] = field(default=None)  # pyright: ignore[reportAssignmentType]
    background_conditioning: str | None = field(default=None)
    background_state: tuple[Any, ...] | None = field(default=None)
    unit_indices: UnitIndices = field(init=False)

    def __post_init__(self, subset: Iterable[int | str] | None) -> None:
        substrate = self.substrate
        if not isinstance(substrate, Substrate):
            hint = (
                "to analyze a System, pass its parts: pyphi.analyze("
                "system.substrate, system.state, subset=system.unit_indices)"
                if isinstance(substrate, System)
                else "build one with pyphi.Substrate(tpm, cm=cm)"
            )
            raise TypeError(
                f"expected a Substrate, got {type(substrate).__name__}; {hint}"
            )
        # Coerce label-states to integer indices before value validation.
        coerced = _coerce_state_to_indices(self.state, substrate.state_space)
        object.__setattr__(self, "state", coerced)
        if subset is None:
            object.__setattr__(self, "unit_indices", tuple(range(substrate.size)))
        else:
            object.__setattr__(
                self,
                "unit_indices",
                substrate.unit_labels.coerce_to_indices(subset),
            )
        if self.partition is None:
            object.__setattr__(
                self, "partition", NullCut(self.unit_indices, substrate.unit_labels)
            )
        else:
            cut_idx = getattr(self.partition, "indices", None)
            if cut_idx is not None and set(cut_idx) != set(self.unit_indices):
                raise ValueError(
                    f"{self.partition} nodes are not equal to "
                    f"system nodes {self.unit_indices}"
                )
        # Resolve external_indices: None resolves to substrate-minus-system
        # (the IIT 4.0 extended-background convention). An explicit override
        # is validated for shape, then accepted as-is.
        if self.external_indices is None:
            all_indices = set(range(substrate.size))
            object.__setattr__(
                self,
                "external_indices",
                tuple(sorted(all_indices - set(self.unit_indices))),
            )
        else:
            ext = tuple(self.external_indices)
            for i in ext:
                if not (0 <= i < substrate.size):
                    raise ValueError(
                        f"external_indices contains out of range index {i}; "
                        f"must satisfy 0 <= i < {substrate.size}"
                    )
            if list(ext) != sorted(ext):
                raise ValueError(f"external_indices must be sorted; got {ext}")
            if len(set(ext)) != len(ext):
                raise ValueError(
                    f"external_indices must not contain duplicates; got {ext}"
                )
            object.__setattr__(self, "external_indices", ext)
        if (
            self.background_conditioning is not None
            and self.background_conditioning not in _VALID_BACKGROUND_CONDITIONING
        ):
            raise ValueError(
                f"background_conditioning={self.background_conditioning!r} "
                f"not in {sorted(_VALID_BACKGROUND_CONDITIONING)} (or None)"
            )
        if self.background_state is not None:
            coerced_bg = _coerce_state_to_indices(
                self.background_state, substrate.state_space
            )
            object.__setattr__(self, "background_state", coerced_bg)
        from pyphi.conf import config as _config

        if _config.infrastructure.validate_system_states:
            self._validate_state_reachable()

    @classmethod
    def from_indices(
        cls,
        substrate: Substrate,
        state: Sequence[int],
        *,
        background_state: Sequence[int] | None = None,
        **kwargs: Any,
    ) -> Self:
        """Create a system from a state given as positions in each unit's list of states.

        This only matters for substrates whose state labels are integers in another
        order than 0, 1, 2. For these, a plain tuple would be read as labels.

        Parameters
        ----------
        substrate : Substrate
            The network that the units belong to.
        state : Sequence of int
            The position of each unit's state.
        background_state : Sequence of int, optional
            The same for the state of the background.
        **kwargs : Any
            Further arguments of :class:`System`.

        Returns
        -------
        System
            The system.
        """
        return cls(
            substrate,
            substrate.state_from_indices(state),
            background_state=(
                None
                if background_state is None
                else substrate.state_from_indices(background_state)
            ),
            **kwargs,
        )

    def inactivate(self, fixed: Mapping[int | str, Any]) -> System:
        """Return this system with some units of its substrate inactivated.

        An inactivated unit is fixed in one state and has no cause-effect power. See
        :meth:`Substrate.inactivate <pyphi.substrate.Substrate.inactivate>`.

        Parameters
        ----------
        fixed : Mapping[int or str, Any]
            The units to inactivate and the state in which to fix each.

        Returns
        -------
        System
            The same units in the same state, in the changed substrate.
        """
        return replace(self, substrate=self.substrate.inactivate(fixed))

    def plot(self, sia: Any = None, **kwargs: Any) -> Any:
        """Plot the system's repertoires with and without its minimum partition.

        This needs the ``visualize`` extra.

        Parameters
        ----------
        sia : SystemIrreducibilityAnalysis or pyphi.Analysis, optional
            The system's analysis, if you have it. By default, it is computed first.
        **kwargs : Any
            Options for :func:`pyphi.visualize.plot_repertoires`.

        Returns
        -------
        tuple[matplotlib.figure.Figure, numpy.ndarray]
            The figure and its two axes, for causes and for effects.
        """
        from pyphi.conf import config
        from pyphi.visualize import plot_repertoires

        if sia is None:
            return plot_repertoires(self, self.sia(), **kwargs)
        from pyphi.analysis import Analysis
        from pyphi.formalism._reuse import check_sia

        analysis = sia.sia if isinstance(sia, Analysis) else sia
        check_sia(self, analysis, for_ces=False)
        recorded = sia.config
        if recorded is None:
            self._recheck_state()
            return plot_repertoires(self, analysis, **kwargs)
        if (
            self.background_conditioning is not None
            and self.background_conditioning
            != recorded.formalism.iit.background_conditioning
        ):
            raise ValueError(
                "the system's background_conditioning conflicts with the SIA"
            )
        with config.override(formalism=recorded.formalism, numerics=recorded.numerics):
            self._recheck_state()
            return plot_repertoires(self, analysis, **kwargs)

    def _validate_state_reachable(self) -> None:
        """Raise an error if no previous state can lead to the current one.

        The treatment of background units that this was checked for is stored.
        """
        validate.state_reachable(self)
        object.__setattr__(
            self, "_checked_conditioning", self._resolved_background_conditioning()
        )

    @contextmanager
    def _analysis_context(
        self, formalism: Any = None, **settings: Any
    ) -> Iterator[None]:
        """Apply the settings of one call, and check the state under them."""
        with analysis_context(
            formalism, background_conditioning=self.background_conditioning, **settings
        ):
            self._recheck_state()
            yield

    def _check_precomputed(self, *, sia: Any = None, distinctions: Any = None) -> None:
        """Check that supplied results fit this system and the active settings."""
        if sia is not None:
            from pyphi.formalism._reuse import check_sia

            check_sia(self, sia)
        if distinctions is not None:
            from pyphi.formalism._reuse import check_distinctions

            check_distinctions(self, distinctions)

    def _recheck_state(self) -> None:
        """Check the state again if background units are treated differently than before.

        Whether a state is reachable depends on that treatment, which the version of IIT
        determines unless the system does. A system that was created without the check
        is not checked here either.
        """
        from pyphi.conf import config as _config

        checked = getattr(self, "_checked_conditioning", None)
        if (
            checked is not None
            and _config.infrastructure.validate_system_states
            and checked != self._resolved_background_conditioning()
        ):
            self._validate_state_reachable()

    def __lt__(self, other: object) -> bool:
        if not isinstance(other, System):
            return NotImplemented
        return len(self.unit_indices) < len(other.unit_indices)

    def __le__(self, other: object) -> bool:
        if not isinstance(other, System):
            return NotImplemented
        return len(self.unit_indices) <= len(other.unit_indices)

    def __gt__(self, other: object) -> bool:
        if not isinstance(other, System):
            return NotImplemented
        return len(self.unit_indices) > len(other.unit_indices)

    def __ge__(self, other: object) -> bool:
        if not isinstance(other, System):
            return NotImplemented
        return len(self.unit_indices) >= len(other.unit_indices)

    def __eq__(self, other: object) -> bool:
        if not isinstance(other, System):
            return NotImplemented
        return (
            self.substrate == other.substrate
            and self.state == other.state
            and self.unit_indices == other.unit_indices
            and self.partition == other.partition
            and self.external_indices == other.external_indices
            and self.background_conditioning == other.background_conditioning
            and self.background_state == other.background_state
        )

    def __getstate__(self) -> dict[str, Any]:
        """Recompute the hash in the receiving process, including for macro systems."""
        state = self.__dict__.copy()
        state.pop("_hash", None)
        return state

    def __hash__(self) -> int:
        cached = self.__dict__.get("_hash")
        if cached is None:
            cached = hash(
                (
                    self.substrate,
                    self.state,
                    self.unit_indices,
                    self.partition,
                    self.external_indices,
                    self.background_conditioning,
                    self.background_state,
                )
            )
            object.__setattr__(self, "_hash", cached)
        return cached

    @cached_property
    def _fingerprint(self) -> bytes:
        """A hash of everything that :meth:`__eq__` compares.

        This is the substrate, the state, the units, the background units, the
        connections cut by the partition and the treatment of the background, but no
        labels. It identifies the system in the cache of repertoires, which equal
        systems share.
        """
        h = hashlib.blake2b(digest_size=32)
        h.update(self.substrate._fingerprint)
        h.update(repr(tuple(self.state)).encode())
        h.update(repr(tuple(self.unit_indices)).encode())
        h.update(repr(tuple(self.external_indices)).encode())
        h.update(repr(tuple(sorted(self.partition.indices))).encode())
        h.update(repr(sorted(self.partition.removed_edges())).encode())
        h.update(repr(self.background_conditioning).encode())
        h.update(repr(self.background_state).encode())
        return h.digest()

    @property
    def fingerprint(self) -> str:
        """A hash that identifies the system, whatever its labels.

        Systems with the same transition probabilities, connections, state and units
        have the same one. Results record it, so that PyPhi can check which system they
        belong to.
        """
        return self._fingerprint.hex()

    @cached_property
    def _effective_cm(self) -> Any:
        """Declared connectivity intersected with edges implied by the TPM.

        Preserves any cuts or restricted connectivity in :attr:`cm` while
        dropping unused edges absent from the substrate TPM.
        """
        effective = (
            (np.asarray(self.cm) != 0)
            & (self.substrate.factored_tpm._effective_cm_array() != 0)
        ).astype(int)
        effective.setflags(write=False)
        return effective

    @cached_property
    def _purview_fingerprint(self) -> bytes:
        """A hash of the connections and the units, for the cache of purviews.

        Connections that the transition probabilities don't need are left out.
        """
        cm = np.asarray(self._effective_cm)
        h = hashlib.blake2b(digest_size=24)
        h.update(str(cm.shape[0]).encode())
        h.update(b"|")
        h.update(np.asarray(self.unit_indices, dtype=np.int64).tobytes())
        h.update(b"|")
        h.update((cm != 0).tobytes())
        return h.digest()

    def __len__(self) -> int:
        return len(self.unit_indices)

    def _unit_labels(self) -> tuple[str, ...]:
        """The labels of the system's units, in order."""
        return tuple(
            str(label) for label in self.unit_labels.coerce_to_labels(self.unit_indices)
        )

    def _to_pandas(self):
        import pandas as pd

        labels = self._unit_labels()
        rows = [
            {"unit": idx, "label": label, "state": self.state[idx]}
            for label, idx in zip(labels, self.unit_indices, strict=True)
        ]
        return pd.DataFrame(rows)

    def _describe(self, verbosity: int) -> Description:
        from pyphi.core.repertoire_algebra import _MAX_REPERTOIRE_SUBSTRATE_SIZE
        from pyphi.core.tpm import _display
        from pyphi.display import Inline

        labels = list(self._unit_labels())
        label_str = _display.format_items(labels)
        compact = f"System({label_str})"
        if verbosity == LOW:
            return Description(title="System", compact=compact)
        state_str = _display.format_items(
            [
                f"{label}={self.state[idx]}"
                for label, idx in zip(labels, self.unit_indices, strict=True)
            ]
        )
        rows = [
            Row("Units", label_str),
            Row("State", state_str),
            Row("Substrate", f"{self.substrate.size} units"),
        ]
        if self.external_indices:
            ext_labels = self.unit_labels.coerce_to_labels(self.external_indices)
            rows.append(
                Row(
                    "Background",
                    _display.format_items(
                        [
                            f"{label}={self.state[idx]}"
                            for label, idx in zip(
                                ext_labels, self.external_indices, strict=True
                            )
                        ]
                    ),
                )
            )
        if not isinstance(self.partition, NullCut):
            rows.append(Row("Partition", concise_partition(self.partition)))

        subset_cm = self.substrate.cm[np.ix_(self.unit_indices, self.unit_indices)]
        sections = [
            Section(rows=tuple(rows)),
            Section(
                label="Connectivity",
                body=(_display.connectivity_grid(labels, subset_cm),),
            ),
        ]
        # The conditioned cause/effect marginals are the heavy part — compute
        # them only at HIGH verbosity.
        if verbosity >= HIGH:
            if self.substrate.size <= _MAX_REPERTOIRE_SUBSTRATE_SIZE:
                cause_body = self.proper_cause_marginal.grid_section().body
            else:
                cause_body = (
                    Inline(
                        f"unavailable for substrates with > "
                        f"{_MAX_REPERTOIRE_SUBSTRATE_SIZE} units"
                    ),
                )
            effect = self.proper_effect_marginal.grid_section()
            sections.append(Section(label="Cause TPM", body=cause_body, tone="cause"))
            sections.append(Section(label="Effect TPM", body=effect.body, tone="effect"))
        return Description(
            title="System",
            subtitle=f"{len(self.unit_indices)} units · {label_str}",
            sections=tuple(sections),
            compact=compact,
        )

    def __getattr__(self, name: str) -> Any:
        # Called only when normal attribute lookup fails.
        message = f"{type(self).__name__!r} object has no attribute {name!r}"
        if name in _RENAMED_ATTRIBUTES:
            message += f". PyPhi 2.0 renamed it `{_RENAMED_ATTRIBUTES[name]}`"
        raise AttributeError(message)

    def apply_partition(self, partition: DirectedBipartition) -> System:
        """Return this system with a partition that cuts some of its connections.

        Parameters
        ----------
        partition : DirectedBipartition or None
            The partition. ``None`` restores all connections.

        Returns
        -------
        System
            A new system. A unit receives independent, uniformly distributed input in
            place of each connection that is cut.

        Raises
        ------
        ValueError
            If the partition is not of this system's units.
        """
        from pyphi.conf import config as _config
        from pyphi.core.repertoire_algebra import _MAX_REPERTOIRE_SUBSTRATE_SIZE

        if partition is None:
            partition = NullCut(self.unit_indices, self.substrate.unit_labels)
        else:
            cut_idx = getattr(partition, "indices", None)
            if cut_idx is not None and set(cut_idx) != set(self.unit_indices):
                raise ValueError(
                    f"{partition} units are not equal to "
                    f"system units {self.unit_indices}"
                )

        if self._typed_tpm.n_units <= _MAX_REPERTOIRE_SUBSTRATE_SIZE:
            _ = self.cause_marginal
        else:
            _ = self.proper_cause_marginal
        _ = self.effect_marginal
        # The cut can be the first caller to request causal marginalization
        # after a background convention change. Share its unrounded data
        # alongside the two per-convention marginal caches.
        _ = self._cause_tails

        cls = type(self)
        new: System = object.__new__(cls)
        src = self.__dict__
        dst = new.__dict__
        if cls is System:
            dst["substrate"] = self.substrate
            dst["state"] = self.state
            dst["partition"] = partition
            dst["external_indices"] = self.external_indices
            dst["background_conditioning"] = self.background_conditioning
            dst["background_state"] = self.background_state
            dst["unit_indices"] = self.unit_indices
        else:
            for f in fields(cls):
                dst[f.name] = partition if f.name == "partition" else src[f.name]

        for name in (
            "_checked_conditioning",
            "_typed_tpm",
            "_cause_marginals",
            "_cause_tails",
            "_proper_cause_marginals",
            "effect_marginal",
            "proper_effect_marginal",
            "unit_labels",
            "proper_state",
            "size",
            "tpm_size",
            "units",
        ):
            if name in src:
                dst[name] = src[name]

        if _config.infrastructure.validate_system_states:
            if "_checked_conditioning" not in dst:
                new._validate_state_reachable()
            else:
                new._recheck_state()
        return new

    # ---- cached cheap derived properties ----

    @cached_property
    def unit_labels(self) -> Any:
        """The labels of all units of the substrate."""
        return self.substrate.unit_labels

    def to_networkx(self, connectivity: str = "inferred") -> Any:
        """Return the network as a NetworkX graph with the current states.

        This needs the ``visualize`` extra.

        Parameters
        ----------
        connectivity : {"inferred", "declared"}, optional
            ``"inferred"`` (the default) includes the connections that make a difference
            to the transition probabilities. ``"declared"`` includes those of ``cm``.

        Returns
        -------
        networkx.DiGraph
            A graph of all units of the substrate. Each node has the attributes
            ``state`` and ``in_system``.
        """
        from pyphi import graph

        return graph.system_to_networkx(self, connectivity)

    @cached_property
    def proper_state(self) -> Any:
        """The states of the system's own units, in order."""
        return utils.state_of(self.unit_indices, self.state)

    @cached_property
    def _typed_tpm(self) -> Any:
        """The transition probabilities of the substrate."""
        return self.substrate.factored_tpm

    def _resolved_background_conditioning(self) -> str:
        """Return how the background is treated, by this system or by default."""
        if self.background_conditioning is not None:
            return self.background_conditioning
        from pyphi.conf import config as _config

        return _config.formalism.iit.background_conditioning

    @cached_property
    def _cause_tails(self) -> _CauseTails:
        """Probabilities that an average over background units would round to 0."""
        return {}

    @cached_property
    def _cause_marginals(self) -> dict[str, CauseMarginals]:
        """Cause probabilities by treatment of the background, computed when needed."""
        return {}

    @cached_property
    def _proper_cause_marginals(self) -> dict[str, FactoredTPM]:
        """The same for the system's own units only."""
        return {}

    @property
    def _background_reference_state(self) -> tuple[int, ...]:
        """The state in which background units are held."""
        return self.background_state if self.background_state is not None else self.state

    @property
    def cause_marginal(self) -> CauseMarginals:
        """The transition probabilities used for causes.

        They give the probability of each system unit's current state, conditional on
        the previous states of the system's units. The previous states of the background
        units are averaged over, weighted by their probability given the current state
        of the substrate (Albantakis et al. 2023, Eq. 4). If ``background_conditioning``
        is ``"CONDITION_CURRENT_STATE"``, these units are held in their current states
        instead.
        """
        convention = self._resolved_background_conditioning()
        if convention not in self._cause_marginals:
            if convention == "CONDITION_CURRENT_STATE":
                external_state = utils.state_of(
                    self.external_indices, self._background_reference_state
                )
                background = dict(
                    zip(self.external_indices, external_state, strict=True)
                )
                marginals = _condition_cause(
                    self._typed_tpm, self.unit_indices, background
                )
            else:
                marginals = _marginalize_cause(
                    self._typed_tpm,
                    self.state,
                    self.unit_indices,
                    _tails=self._cause_tails,
                )
            self._cause_marginals[convention] = marginals
        return self._cause_marginals[convention]

    @cached_property
    def effect_marginal(self) -> FactoredTPM:
        """The transition probabilities used for effects.

        They give the probability of each unit's next state, conditional on the current
        states of the system's units. The background units are held in their current
        states (Albantakis et al. 2023, Eq. 3).
        """
        external_state = utils.state_of(
            self.external_indices, self._background_reference_state
        )
        background = dict(zip(self.external_indices, external_state, strict=False))
        return _effect_marginal_factored(self._typed_tpm, background)

    @cached_property
    def proper_effect_marginal(self) -> FactoredTPM:
        """The transition probabilities used for effects, with the system's units only.

        This is :attr:`effect_marginal` without the axes of the units outside the
        system. Units that are neither in the system nor in the background are averaged
        over uniformly.
        """
        factored = self.effect_marginal
        system = set(self.unit_indices)
        position = {node: slot for slot, node in enumerate(self.unit_indices)}
        tables = []
        parents = []
        for i in self.unit_indices:
            table = factored.compact_factor(i)
            unit_parents = factored.parents(i)
            # Non-system axes left free (neither in the system nor external,
            # as under noise_background) are marginalized uniformly; conditioned
            # background units were already dropped from ``parents``.
            free = tuple(axis for axis, p in enumerate(unit_parents) if p not in system)
            if free:
                table = mean_axes_pairwise(table, free)
            tables.append(table)
            parents.append(tuple(position[p] for p in unit_parents if p in system))
        return FactoredTPM.from_factors(
            tables,
            parents,
            state_space=(
                tuple(self.substrate.state_space[i] for i in self.unit_indices)
                if self.unit_indices
                else None
            ),
            unit_labels=self._unit_labels(),
        )

    def _restrict_to_system_inputs(self, factor: np.ndarray) -> np.ndarray:
        """Remove the axes of units outside the system from a table of probabilities.

        Axes of units that are neither in the system nor in the background are averaged
        over uniformly.
        """
        system = set(self.unit_indices)
        drop = tuple(j for j in range(self._typed_tpm.n_units) if j not in system)
        if not drop:
            return factor
        free = tuple(j for j in drop if factor.shape[j] != 1)
        if free:
            factor = mean_axes_pairwise(factor, free, keepdims=True)
        return np.squeeze(factor, axis=drop)

    @property
    def proper_cause_marginal(self) -> FactoredTPM:
        """The transition probabilities used for causes, with the system's units only.

        This is :attr:`cause_marginal` without the axes of the units outside the system.
        Units that are neither in the system nor in the background are averaged over
        uniformly.
        """
        from pyphi.core.repertoire_algebra import _MAX_REPERTOIRE_SUBSTRATE_SIZE

        convention = self._resolved_background_conditioning()
        if convention not in self._proper_cause_marginals:
            if self._typed_tpm.n_units > _MAX_REPERTOIRE_SUBSTRATE_SIZE:
                self._proper_cause_marginals[convention] = (
                    self._proper_cause_marginal_compact(convention)
                )
            else:
                marginals = self.cause_marginal
                self._proper_cause_marginals[convention] = FactoredTPM(
                    factors=[
                        self._restrict_to_system_inputs(marginals.factor(i))
                        for i in self.unit_indices
                    ],
                    state_space=(
                        tuple(self.substrate.state_space[i] for i in self.unit_indices)
                        if self.unit_indices
                        else None
                    ),
                    unit_labels=self._unit_labels(),
                )
        return self._proper_cause_marginals[convention]

    def _proper_cause_marginal_compact(self, convention: str) -> FactoredTPM:
        """Compute :attr:`proper_cause_marginal` from tables over inputs only.

        NumPy arrays cannot have one axis per unit for more than 63 units.
        """
        if convention == "CONDITION_CURRENT_STATE":
            return self.proper_effect_marginal

        from pyphi.core.tpm.marginalization import cause_marginal_compact

        position = {node: slot for slot, node in enumerate(self.unit_indices)}
        compact_tables, compact_inputs = cause_marginal_compact(
            self._typed_tpm, self.state, self.unit_indices, _tails=self._cause_tails
        )
        tables = [compact_tables[i] for i in self.unit_indices]
        parents = [
            tuple(position[p] for p in compact_inputs[i]) for i in self.unit_indices
        ]
        return FactoredTPM.from_factors(
            tables,
            parents,
            state_space=(
                tuple(self.substrate.state_space[i] for i in self.unit_indices)
                if self.unit_indices
                else None
            ),
            unit_labels=self._unit_labels(),
        )

    @cached_property
    def cm(self) -> Any:
        """The substrate's connectivity matrix, without the connections that are cut."""
        return self.partition.apply_cut(self.substrate.cm)

    @cached_property
    def proper_cm(self) -> Any:
        """The connections among the system's units, without those that are cut."""
        return connectivity.subadjacency(self.cm, self.unit_indices)

    @cached_property
    def connectivity_matrix(self) -> Any:
        """Another name for :attr:`cm`."""
        return self.cm

    @cached_property
    def partition_indices(self) -> UnitIndices:
        """The indices of the units that a partition divides.

        These are the system's units.
        """
        return self.unit_indices

    @cached_property
    def partition_unit_labels(self) -> Any:
        """The labels of the units that a partition divides."""
        from pyphi.labels import UnitLabels

        if self.partition_indices == self.unit_indices:
            return self.unit_labels
        labels = self.unit_labels.coerce_to_labels(self.partition_indices)
        return UnitLabels(labels, self.partition_indices)

    @cached_property
    def is_partitioned(self) -> bool:
        """Whether some of the system's connections are cut."""
        return not isinstance(self.partition, NullCut)

    @cached_property
    def size(self) -> int:
        """The number of units in the system."""
        return len(self.unit_indices)

    @cached_property
    def tpm_size(self) -> int:
        """The number of units in the substrate."""
        return self.substrate.size

    @cached_property
    def units(self) -> tuple[Any, ...]:
        """The system's units, each with its index, label and current state."""
        from pyphi.models.state_specification import UnitState

        return tuple(
            UnitState(
                index=i,
                state=int(self.state[i]),
                label=self.unit_labels.index2label(i),
            )
            for i in self.unit_indices
        )

    @cached_property
    def partitioned_mechanisms(self) -> Any:
        """The mechanisms that the partition divides.

        A mechanism is divided if a connection between two of its units is cut. Every
        subset of the units is checked, so the time taken doubles with each unit.
        """
        return list(self.partition.all_cut_mechanisms())

    @cached_property
    def _index2unit_by_convention(self) -> dict[str, dict[int, _UnitFactors]]:
        """The factors of each unit, by treatment of the background."""
        return {}

    @property
    def _index2unit(self) -> dict[int, _UnitFactors]:
        """The factors of each unit for the current treatment of the background."""
        from pyphi.core._unit_factors import build_unit_factors

        convention = self._resolved_background_conditioning()
        if convention not in self._index2unit_by_convention:
            self._index2unit_by_convention[convention] = build_unit_factors(
                self.cause_marginal,
                self.effect_marginal,
                self.cm,
                self.state,
                self.unit_indices,
            )
        return self._index2unit_by_convention[convention]

    @cached_property
    def null_distinction(self) -> Any:
        """The distinction of an empty mechanism, with φ = 0."""
        from pyphi.core import repertoire_algebra as ra

        return ra.null_distinction(self)

    # ---- repertoire algebra proxies ----

    def cause_repertoire(self, mechanism: Any, purview: Any, **kwargs: Any) -> Any:
        """Return the probability of each previous state of a purview, given a mechanism.

        This is the cause repertoire: a distribution that is conditional on the
        mechanism's current state. It follows from :meth:`forward_cause_repertoire` by
        Bayes' rule, with a uniform prior (Albantakis et al. 2023, Eq. 33).

        Parameters
        ----------
        mechanism : Sequence of int or str
            The units whose current state is given.
        purview : Sequence of int or str
            The units whose previous states are considered.
        **kwargs : Any
            There are no further options. For another state of the mechanism, use
            :meth:`forward_cause_repertoire`.

        Returns
        -------
        numpy.ndarray
            The probabilities, with one axis for each unit of the *substrate*, in index
            order. Units outside the purview have an axis of size 1, which ``squeeze()``
            removes.
        """
        from pyphi.core import repertoire_algebra as ra

        mechanism, purview, state = self._coerce_pair(
            mechanism, purview, kwargs.pop("mechanism_state", None)
        )
        if state is not None:
            kwargs["mechanism_state"] = state
        return ra.cause_repertoire(self, mechanism, purview, **kwargs)

    def effect_repertoire(self, mechanism: Any, purview: Any, **kwargs: Any) -> Any:
        """Return the probability of each next state of a purview, given a mechanism.

        This is the effect repertoire: a distribution that is conditional on the
        mechanism's current state (Albantakis et al. 2023, Eq. 29).

        Parameters
        ----------
        mechanism : Sequence of int or str
            The units whose current state is given.
        purview : Sequence of int or str
            The units whose next states are considered.
        **kwargs : Any
            ``mechanism_state``: another state of the mechanism to use, in the order of
            ``mechanism``.

        Returns
        -------
        numpy.ndarray
            The probabilities, with one axis for each unit of the *substrate*, in index
            order. Units outside the purview have an axis of size 1, which ``squeeze()``
            removes.
        """
        from pyphi.core import repertoire_algebra as ra

        mechanism, purview, state = self._coerce_pair(
            mechanism, purview, kwargs.pop("mechanism_state", None)
        )
        if state is not None:
            kwargs["mechanism_state"] = state
        return ra.effect_repertoire(self, mechanism, purview, **kwargs)

    def repertoire(
        self, direction: Any, mechanism: Any, purview: Any, **kwargs: Any
    ) -> Any:
        """Return the cause or effect repertoire of a mechanism over a purview.

        Parameters
        ----------
        direction : Direction
            ``Direction.CAUSE`` for :meth:`cause_repertoire`, or ``Direction.EFFECT``
            for :meth:`effect_repertoire`.
        mechanism : Sequence of int or str
            The units whose current state is given.
        purview : Sequence of int or str
            The units whose previous or next states are considered.
        **kwargs : Any
            Further options of the method for that direction.

        Returns
        -------
        numpy.ndarray
            The probabilities.
        """
        from pyphi.direction import Direction

        if direction == Direction.CAUSE:
            return self.cause_repertoire(mechanism, purview, **kwargs)
        if direction == Direction.EFFECT:
            return self.effect_repertoire(mechanism, purview, **kwargs)
        validate._coerce_direction(direction)
        raise AssertionError("unreachable")

    def unconstrained_cause_repertoire(self, purview: Any) -> Any:
        """Return the cause repertoire of a purview without a mechanism.

        It is a uniform distribution.

        Parameters
        ----------
        purview : Sequence of int or str
            The units whose previous states are considered.

        Returns
        -------
        numpy.ndarray
            The probabilities, laid out as for :meth:`cause_repertoire`.
        """
        from pyphi.core import repertoire_algebra as ra

        return ra.unconstrained_cause_repertoire(self, self._coerce_units(purview))

    def unconstrained_effect_repertoire(self, purview: Any) -> Any:
        """Return the effect repertoire of a purview without a mechanism.

        It is the product of the distributions of the purview's units, each averaged
        over all states of the unit's inputs.

        Parameters
        ----------
        purview : Sequence of int or str
            The units whose next states are considered.

        Returns
        -------
        numpy.ndarray
            The probabilities, laid out as for :meth:`effect_repertoire`.
        """
        from pyphi.core import repertoire_algebra as ra

        return ra.unconstrained_effect_repertoire(self, self._coerce_units(purview))

    def unconstrained_repertoire(self, direction: Any, purview: Any) -> Any:
        """Return the cause or effect repertoire of a purview without a mechanism.

        Parameters
        ----------
        direction : Direction
            ``Direction.CAUSE`` or ``Direction.EFFECT``.
        purview : Sequence of int or str
            The units whose previous or next states are considered.

        Returns
        -------
        numpy.ndarray
            The probabilities.
        """
        from pyphi.core import repertoire_algebra as ra

        return ra.unconstrained_repertoire(self, direction, self._coerce_units(purview))

    def partitioned_repertoire(
        self,
        direction: Any,
        partition: Any,
        *,
        mechanism_measure: Any,
        **kwargs: Any,
    ) -> Any:
        """Return the repertoire of a mechanism and purview that are partitioned.

        Each part of the purview then depends only on the mechanism units in the same
        part, so the result is the product of the parts' own repertoires.

        Parameters
        ----------
        direction : Direction
            ``Direction.CAUSE`` or ``Direction.EFFECT``.
        partition : JointPartition
            The parts, each with some units of the mechanism and of the purview.
        mechanism_measure : str or measure
            The measure of difference that the result is for. It determines whether one
            probability or a whole distribution is returned.
        **kwargs : Any
            ``state``: the state of the purview, which the measures of IIT 4.0 require.
            ``mechanism_state``: another state of the mechanism to use. Both are given
            in the order of ``partition.purview`` and ``partition.mechanism``, as
            positions in each unit's list of states.

        Returns
        -------
        float or numpy.ndarray
            For the measures of IIT 4.0, the probability of ``state``. For other
            measures, the distribution over all states of the purview.
        """
        from pyphi.core import repertoire_algebra as ra
        from pyphi.measures.distribution import resolve_mechanism_measure
        from pyphi.measures.protocols import satisfies_composite_measure

        mechanism_measure = _resolve_measure(
            "mechanism_measure", mechanism_measure, resolve_mechanism_measure
        )
        if "state" in kwargs and satisfies_composite_measure(mechanism_measure):
            # Check every unit before an impossible part can return zero.
            state = validate.state_indices(kwargs["state"])
            validate.unit_states(
                state, self.substrate.factored_tpm.alphabet_sizes, partition.purview
            )
            kwargs["state"] = state
        if kwargs.get("mechanism_state") is not None:
            from pyphi.direction import Direction

            if direction == Direction.EFFECT or satisfies_composite_measure(
                mechanism_measure
            ):
                override = validate.state_indices(kwargs["mechanism_state"])
                validate.unit_states(
                    override,
                    self.substrate.factored_tpm.alphabet_sizes,
                    partition.mechanism,
                )
                kwargs["mechanism_state"] = override
        return ra.partitioned_repertoire(
            self, direction, partition, mechanism_measure=mechanism_measure, **kwargs
        )

    def expand_repertoire(
        self,
        direction: Any,
        repertoire_array: Any,
        new_purview: Any | None = None,
    ) -> Any:
        """Return a repertoire extended to more units.

        The added units are independent of the others and have their unconstrained
        repertoire.

        Parameters
        ----------
        direction : Direction
            ``Direction.CAUSE`` or ``Direction.EFFECT``, the kind of repertoire.
        repertoire_array : numpy.ndarray
            The repertoire.
        new_purview : Sequence of int or str, optional
            The larger purview. By default, all units of the system.

        Returns
        -------
        numpy.ndarray
            The distribution over the larger purview.

        Raises
        ------
        ValueError
            If ``new_purview`` does not contain the original purview.
        """
        from pyphi.core import repertoire_algebra as ra

        return ra.expand_repertoire(
            self,
            direction,
            repertoire_array,
            new_purview=None if new_purview is None else self._coerce_units(new_purview),
        )

    def expand_cause_repertoire(
        self, repertoire_array: Any, new_purview: Any | None = None
    ) -> Any:
        """Return a cause repertoire extended to more units.

        Parameters
        ----------
        repertoire_array : numpy.ndarray
            The repertoire.
        new_purview : Sequence of int or str, optional
            The larger purview, as in :meth:`expand_repertoire`.

        Returns
        -------
        numpy.ndarray
            The distribution over the larger purview.
        """
        from pyphi.direction import Direction

        return self.expand_repertoire(Direction.CAUSE, repertoire_array, new_purview)

    def expand_effect_repertoire(
        self, repertoire_array: Any, new_purview: Any | None = None
    ) -> Any:
        """Return an effect repertoire extended to more units.

        Parameters
        ----------
        repertoire_array : numpy.ndarray
            The repertoire.
        new_purview : Sequence of int or str, optional
            The larger purview, as in :meth:`expand_repertoire`.

        Returns
        -------
        numpy.ndarray
            The distribution over the larger purview.
        """
        from pyphi.direction import Direction

        return self.expand_repertoire(Direction.EFFECT, repertoire_array, new_purview)

    def forward_cause_repertoire(
        self,
        mechanism: Any,
        purview: Any,
        purview_state: Any | None = None,
        *,
        mechanism_state: Any | None = None,
    ) -> Any:
        """Return the probability of a mechanism's state, given each purview state.

        This is the forward cause repertoire (Albantakis et al. 2023, Eq. 30). Divided
        by its sum, it is the :meth:`cause_repertoire`.

        Parameters
        ----------
        mechanism : Sequence of int or str
            The units whose current state is considered.
        purview : Sequence of int or str
            The units whose previous states are given.
        purview_state : Sequence of int, optional
            A single state of the purview to evaluate, in the order of ``purview``. The
            result is NaN for all others.
        mechanism_state : Sequence of int, optional
            Another state of the mechanism to use, in the order of ``mechanism``.

        Returns
        -------
        numpy.ndarray
            The probabilities, laid out as for :meth:`cause_repertoire`. They do not add
            up to 1 in general.
        """
        from pyphi.core import repertoire_algebra as ra

        mechanism, purview, mechanism_state, purview_state = self._coerce_pair(
            mechanism, purview, mechanism_state, purview_state
        )
        return ra.forward_cause_repertoire(
            self, mechanism, purview, purview_state, mechanism_state
        )

    def forward_effect_repertoire(
        self, mechanism: Any, purview: Any, **kwargs: Any
    ) -> Any:
        """Return the forward effect repertoire, which is the effect repertoire.

        Parameters
        ----------
        mechanism : Sequence of int or str
            The units whose current state is given.
        purview : Sequence of int or str
            The units whose next states are considered.
        **kwargs : Any
            Further options of :meth:`effect_repertoire`.

        Returns
        -------
        numpy.ndarray
            The probabilities.
        """
        from pyphi.core import repertoire_algebra as ra

        mechanism, purview, state = self._coerce_pair(
            mechanism, purview, kwargs.pop("mechanism_state", None)
        )
        if state is not None:
            kwargs["mechanism_state"] = state
        return ra.forward_effect_repertoire(self, mechanism, purview, **kwargs)

    def forward_repertoire(
        self,
        direction: Any,
        mechanism: Any,
        purview: Any,
        purview_state: Any | None = None,
        **kwargs: Any,
    ) -> Any:
        """Return the forward cause or effect repertoire of a mechanism over a purview.

        Parameters
        ----------
        direction : Direction
            ``Direction.CAUSE`` for :meth:`forward_cause_repertoire`, or
            ``Direction.EFFECT`` for :meth:`forward_effect_repertoire`.
        mechanism : Sequence of int or str
            The units of the mechanism.
        purview : Sequence of int or str
            The units of the purview.
        purview_state : Sequence of int, optional
            A single state of the purview to evaluate, in the order of ``purview``. It
            has no influence on an effect repertoire.
        **kwargs : Any
            Further options of the method for that direction.

        Returns
        -------
        numpy.ndarray
            The probabilities.
        """
        from pyphi.direction import Direction

        if direction == Direction.CAUSE:
            return self.forward_cause_repertoire(
                mechanism, purview, purview_state, **kwargs
            )
        if direction == Direction.EFFECT:
            if purview_state is not None:
                from pyphi.core import repertoire_algebra as ra

                # Validate the optional position even though effects always
                # return the entire array. Preserve shared unit iterators.
                mechanism, purview, state, _ = self._coerce_pair(
                    mechanism,
                    purview,
                    kwargs.pop("mechanism_state", None),
                    purview_state,
                )
                if state is not None:
                    kwargs["mechanism_state"] = state
                return ra.forward_effect_repertoire(self, mechanism, purview, **kwargs)
            return self.forward_effect_repertoire(mechanism, purview, **kwargs)
        validate._coerce_direction(direction)
        raise AssertionError("unreachable")

    def unconstrained_forward_cause_repertoire(
        self, mechanism: Any, purview: Any
    ) -> Any:
        """Return the forward cause repertoire averaged over the purview's states.

        It gives the probability of the mechanism's state without knowledge of the
        purview (Albantakis et al. 2023, Eq. 32).

        Parameters
        ----------
        mechanism : Sequence of int or str
            The units whose current state is considered.
        purview : Sequence of int or str
            The units whose previous states are averaged over.

        Returns
        -------
        numpy.ndarray
            The probability, repeated for every state of the purview.
        """
        from pyphi.core import repertoire_algebra as ra

        return ra.unconstrained_forward_cause_repertoire(
            self, *self._coerce_pair(mechanism, purview)
        )

    def unconstrained_forward_effect_repertoire(
        self, mechanism: Any, purview: Any
    ) -> Any:
        """Return the effect repertoire averaged over all states of the mechanism.

        Intrinsic information compares the effect repertoire with this one (Albantakis
        et al. 2023, Eq. 31).

        Parameters
        ----------
        mechanism : Sequence of int or str
            The units whose states are averaged over.
        purview : Sequence of int or str
            The units whose next states are considered.

        Returns
        -------
        numpy.ndarray
            The probabilities, laid out as for :meth:`effect_repertoire`.
        """
        from pyphi.core import repertoire_algebra as ra

        return ra.unconstrained_forward_effect_repertoire(
            self, *self._coerce_pair(mechanism, purview)
        )

    def unconstrained_forward_repertoire(
        self, direction: Any, mechanism: Any, purview: Any
    ) -> Any:
        """Return the unconstrained forward cause or effect repertoire.

        Parameters
        ----------
        direction : Direction
            ``Direction.CAUSE`` or ``Direction.EFFECT``.
        mechanism : Sequence of int or str
            The units of the mechanism.
        purview : Sequence of int or str
            The units of the purview.

        Returns
        -------
        numpy.ndarray
            The probabilities.
        """
        from pyphi.core import repertoire_algebra as ra

        return ra.unconstrained_forward_repertoire(
            self, direction, *self._coerce_pair(mechanism, purview)
        )

    def forward_cause_probability(
        self,
        mechanism: Any,
        purview: Any,
        purview_state: Any,
        mechanism_state: Any | None = None,
    ) -> float:
        """Return the probability of a mechanism's state, given one purview state.

        Parameters
        ----------
        mechanism : Sequence of int or str
            The units whose current state is considered.
        purview : Sequence of int or str
            The units whose previous state is given.
        purview_state : Sequence of int
            The state of the purview, in the order of ``purview``, as positions in each
            unit's list of states.
        mechanism_state : Sequence of int, optional
            Another state of the mechanism to use, in the order of ``mechanism``.

        Returns
        -------
        float
            The probability.
        """
        from pyphi.core import repertoire_algebra as ra

        mechanism, purview, mechanism_state, purview_state = self._coerce_pair(
            mechanism, purview, mechanism_state, purview_state
        )
        return ra.forward_cause_probability(
            self, mechanism, purview, purview_state, mechanism_state
        )

    def forward_effect_probability(
        self,
        mechanism: Any,
        purview: Any,
        purview_state: Any,
        mechanism_state: Any | None = None,
    ) -> float:
        """Return the probability of one next purview state, given a mechanism's state.

        Parameters
        ----------
        mechanism : Sequence of int or str
            The units whose current state is given.
        purview : Sequence of int or str
            The units whose next state is considered.
        purview_state : Sequence of int
            The state of the purview, in the order of ``purview``, as positions in each
            unit's list of states.
        mechanism_state : Sequence of int, optional
            Another state of the mechanism to use, in the order of ``mechanism``.

        Returns
        -------
        float
            The probability.
        """
        from pyphi.core import repertoire_algebra as ra

        mechanism, purview, mechanism_state, purview_state = self._coerce_pair(
            mechanism, purview, mechanism_state, purview_state
        )
        return ra.forward_effect_probability(
            self, mechanism, purview, purview_state, mechanism_state=mechanism_state
        )

    def forward_probability(
        self,
        direction: Any,
        mechanism: Any,
        purview: Any,
        purview_state: Any,
        **kwargs: Any,
    ) -> float:
        """Return the forward probability of a mechanism and a purview in given states.

        Parameters
        ----------
        direction : Direction
            ``Direction.CAUSE`` for :meth:`forward_cause_probability`, or
            ``Direction.EFFECT`` for :meth:`forward_effect_probability`.
        mechanism : Sequence of int or str
            The units of the mechanism.
        purview : Sequence of int or str
            The units of the purview.
        purview_state : Sequence of int
            The state of the purview, in the order of ``purview``, as positions in each
            unit's list of states.
        **kwargs : Any
            Further options of the method for that direction.

        Returns
        -------
        float
            The probability.
        """
        from pyphi.direction import Direction

        if direction == Direction.CAUSE:
            return self.forward_cause_probability(
                mechanism, purview, purview_state, **kwargs
            )
        if direction == Direction.EFFECT:
            return self.forward_effect_probability(
                mechanism, purview, purview_state, **kwargs
            )
        validate._coerce_direction(direction)
        raise AssertionError("unreachable")

    # ---- info / phi proxies ----

    def _info_kwargs(self, caller: str, kwargs: dict[str, Any]) -> dict[str, Any]:
        """Check the options of :meth:`cause_info` and similar methods.

        They are returned with the measure in place of its name. Without a measure, the
        configured ``mechanism_phi_measure`` is used. Only IIT 3.0
        defines these quantities for it, so under other versions a measure is required.
        """
        from pyphi.conf import config as _config
        from pyphi.conf import reject_unknown_kwargs
        from pyphi.measures.distribution import resolve_mechanism_measure

        reject_unknown_kwargs(
            f"System.{caller}", kwargs, ["repertoire_distance", "state"]
        )
        alphabet_sizes = self.substrate.factored_tpm.alphabet_sizes
        if kwargs.get("repertoire_distance") is not None:
            kwargs["repertoire_distance"] = _resolve_measure(
                "repertoire_distance",
                kwargs["repertoire_distance"],
                lambda name: resolve_mechanism_measure(name, alphabet_sizes),
            )
            return kwargs
        version = _config.formalism.iit.version
        if version != "IIT_3_0":
            raise TypeError(
                f"System.{caller}() with the configured measure is an IIT 3.0 "
                "quantity (the distance between a mechanism's repertoire and "
                f"the unconstrained repertoire) and is not defined under "
                f"{version}; pass repertoire_distance= to choose a distance, "
                "such as 'KLD'. Under IIT 4.0, a mechanism's intrinsic "
                "specification of its purview is on System.mic() and "
                "System.mie() (mice.specified_state.intrinsic_specification) "
                "or System.intrinsic_specification(), and the system's is "
                "System.sia().intrinsic_specification."
            )
        kwargs["repertoire_distance"] = resolve_mechanism_measure(
            _config.formalism.iit.mechanism_phi_measure, alphabet_sizes
        )
        return kwargs

    def _info(
        self, query: Any, mechanism: Any, purview: Any, kwargs: dict[str, Any]
    ) -> float:
        """Compute a quantity such as :meth:`cause_info` for units in any order."""
        if kwargs.get("state") is None:
            mechanism, purview = self._coerce_pair(mechanism, purview)
        else:
            mechanism, purview, _, kwargs["state"] = self._coerce_pair(
                mechanism, purview, None, kwargs["state"]
            )
        return query(
            self, mechanism, purview, **self._info_kwargs(query.__name__, kwargs)
        )

    def cause_info(self, mechanism: Any, purview: Any, **kwargs: Any) -> float:
        """Return the cause information of a mechanism over a purview, from IIT 3.0.

        This is the distance between the cause repertoire and the unconstrained one.

        Parameters
        ----------
        mechanism : Sequence of int or str
            The units of the mechanism.
        purview : Sequence of int or str
            The units of the purview.
        **kwargs : Any
            ``repertoire_distance``: the name of the distance. It is required unless the
            active version is IIT 3.0. ``state``: the state of the purview, for
            distances that depend on it.

        Returns
        -------
        float
            The distance.
        """
        from pyphi.core import repertoire_algebra as ra

        return self._info(ra.cause_info, mechanism, purview, kwargs)

    def effect_info(self, mechanism: Any, purview: Any, **kwargs: Any) -> float:
        """Return the effect information of a mechanism over a purview, from IIT 3.0.

        This is the distance between the effect repertoire and the unconstrained one.

        Parameters
        ----------
        mechanism : Sequence of int or str
            The units of the mechanism.
        purview : Sequence of int or str
            The units of the purview.
        **kwargs : Any
            The options of :meth:`cause_info`.

        Returns
        -------
        float
            The distance.
        """
        from pyphi.core import repertoire_algebra as ra

        return self._info(ra.effect_info, mechanism, purview, kwargs)

    def cause_effect_info(self, mechanism: Any, purview: Any, **kwargs: Any) -> float:
        """Return the smaller of the cause and effect information, from IIT 3.0.

        Parameters
        ----------
        mechanism : Sequence of int or str
            The units of the mechanism.
        purview : Sequence of int or str
            The units of the purview.
        **kwargs : Any
            The options of :meth:`cause_info`.

        Returns
        -------
        float
            The smaller of :meth:`cause_info` and :meth:`effect_info`.
        """
        from pyphi.core import repertoire_algebra as ra

        return self._info(ra.cause_effect_info, mechanism, purview, kwargs)

    def intrinsic_specification(
        self,
        direction: Any,
        mechanism: Any,
        purview: Any,
        *,
        specification_measure: Any,
        **kwargs: Any,
    ) -> Any:
        """Return the state that a mechanism specifies over a purview.

        This is the state of the purview for which the mechanism's current state makes
        the most difference (Mayner et al. 2026, Eq. 12).

        Parameters
        ----------
        direction : Direction
            ``Direction.CAUSE`` or ``Direction.EFFECT``.
        mechanism : Sequence of int or str
            The units of the mechanism.
        purview : Sequence of int or str
            The units of the purview.
        specification_measure : str or measure
            The quantity to maximize over the purview's states. The configured one is
            ``config.formalism.iit.specification_measure``.
        **kwargs : Any
            ``states``: the states of the purview to consider, in the order of
            ``purview``. By default, all of them.

        Returns
        -------
        StateSpecification
            The state and its value. If other states have the same value, to within
            ``config.numerics.precision``, its ``ties`` list them all.
        """
        from pyphi.core import repertoire_algebra as ra
        from pyphi.measures.distribution import resolve_mechanism_measure

        specification_measure = _resolve_measure(
            "specification_measure", specification_measure, resolve_mechanism_measure
        )
        if kwargs.get("states") is None:
            mechanism, purview = self._coerce_pair(mechanism, purview)
        else:
            mechanism, purview, _, *states = self._coerce_pair(
                mechanism, purview, None, *kwargs["states"]
            )
            kwargs["states"] = states
        spec = ra.intrinsic_specification(
            self,
            direction,
            mechanism,
            purview,
            specification_measure=specification_measure,
            **kwargs,
        )
        # Stamp display labels here, at the labeled layer; the kernel that
        # builds the specification stays label-free. Cover the tie family so
        # tied-state cards are labeled too.
        labels = self.unit_labels
        if labels is not None and hasattr(spec, "unit_labels"):
            for tied in {spec, *getattr(spec, "ties", ())}:
                if tied.unit_labels is None:
                    tied.unit_labels = labels
        return spec

    # ---- formalism queries ----
    #
    # System-level entry points (``sia``, ``ces``, ``distinctions``) and the
    # mechanism-level queries used to build them (``find_mip``, ``find_mice``,
    # ``distinction``, ``all_distinctions``, ``evaluate_partition``, …) are
    # exposed as thin convenience methods that dispatch via the active
    # formalism. The same operations live as free functions in
    # :mod:`pyphi.formalism` for callers who prefer that grammar.

    def sia(
        self,
        *,
        formalism: Any = None,
        system_state: Any = None,
        partitions: Any = None,
        partition_scheme: str | None = None,
        directions: Any = None,
        system_measure: Any = None,
        specification_measure: Any = None,
        parallel: bool | None = None,
        progress: bool | None = None,
    ) -> Any:
        """Compute φₛ, the system integrated information, and what determines it.

        Parameters
        ----------
        formalism : str, optional
            An earlier version of IIT to use for this call, as in :func:`pyphi.analyze`.
        system_state : SystemStateSpecification, optional
            The state that the system specifies, if you have computed it already. It has
            to be the one that this method would compute. Whether it is optimal is not
            checked.
        partitions : Iterable of DirectedBipartition, optional
            The partitions to evaluate, in place of all partitions of the scheme.
        partition_scheme : str, optional
            Which partitions to consider, in place of
            ``config.formalism.iit.system_partition_scheme``.
        directions : Iterable of Direction, optional
            ``[Direction.CAUSE]`` or ``[Direction.EFFECT]`` to consider only causes or
            effects. By default, both.
        system_measure : str or measure, optional
            The measure of φₛ, in place of ``config.formalism.iit.system_phi_measure``.
            The measure of the other version of IIT 4.0 also selects that version.
        specification_measure : str or measure, optional
            The measure that determines the specified state, in place of
            ``config.formalism.iit.specification_measure``.
        parallel : bool, optional
            Whether to evaluate partitions in several processes. By default, the
            configuration decides.
        progress : bool, optional
            Whether to show a progress bar. By default, the configuration decides.

        Returns
        -------
        SystemIrreducibilityAnalysis
            φₛ (``phi``), the minimum partition, the specified state and the intrinsic
            information. ``config`` holds the settings that were used.

        Raises
        ------
        TypeError
            If an option other than ``parallel`` or ``progress`` is given under IIT 3.0.
        ValueError
            If a measure or partition scheme is unknown, or if ``system_state`` does not
            fit this system.
        ~pyphi.exceptions.StateUnreachableError
            If no previous state can lead to the system's state under the version of IIT
            that is used.
        """
        from pyphi.cache.disk import maybe_disk_cached
        from pyphi.conf import config
        from pyphi.conf._helpers import check_parallel_flag
        from pyphi.conf._helpers import check_progress_flag
        from pyphi.conf._helpers import reject_unknown_kwargs
        from pyphi.formalism import sia
        from pyphi.measures.distribution import resolve_mechanism_measure
        from pyphi.measures.distribution import resolve_system_measure

        system_measure = _resolve_measure(
            "system_measure", system_measure, resolve_system_measure
        )
        spec = _resolve_measure(
            "specification_measure", specification_measure, resolve_mechanism_measure
        )
        if partition_scheme is not None:
            from pyphi.partition import system_partition_types

            if partition_scheme not in system_partition_types.all():
                raise ValueError(
                    f"unknown partition_scheme {partition_scheme!r}; expected one "
                    f"of {system_partition_types.all()}"
                )
        options = _given(
            system_state=system_state,
            partitions=partitions,
            partition_scheme=partition_scheme,
            directions=directions,
            system_measure=system_measure,
            specification_measure=spec,
            parallel=check_parallel_flag(parallel),
            progress=check_progress_flag(progress),
        )
        with self._analysis_context(
            formalism,
            system_measure=system_measure.name if system_measure is not None else None,
            specification_measure=(
                specification_measure
                if isinstance(specification_measure, str)
                else getattr(spec, "name", None)
            ),
            partition_scheme=partition_scheme,
        ):
            # A warm cache must reject the same unused options as a cold call.
            if config.formalism.iit.version == "IIT_3_0":
                reject_unknown_kwargs("sia", options)
            return maybe_disk_cached(self, "sia", options, lambda: sia(self, **options))

    def ces(
        self,
        *,
        formalism: Any = None,
        sia: Any = None,
        distinctions: Distinctions | None = None,
        allow_unverified: bool = False,
        scope: Any = None,
        parallel: bool | None = None,
        progress: bool | None = None,
    ) -> CauseEffectStructure:
        """Compute the cause-effect structure: the distinctions, their relations and Φ.

        Parameters
        ----------
        formalism : str, optional
            An earlier version of IIT to use for this call, as in :func:`pyphi.analyze`.
        sia : SystemIrreducibilityAnalysis, optional
            The result of :meth:`sia`, if you have it. By default, it is computed first.
        distinctions : Distinctions, optional
            The result of :meth:`distinctions`, if you have it. By default, they are
            computed. To compare structures for different states that the system
            specifies, use those from ``distinctions()`` without ``congruent=True``.
        allow_unverified : bool, optional
            Accept a ``sia`` or ``distinctions`` for which PyPhi cannot check that they
            belong to this system, such as those from an old file. By default, they are
            rejected.
        scope : CESScope, optional
            The mechanisms and purviews to evaluate. By default, all of them. It cannot
            be combined with ``distinctions``.
        parallel : bool, optional
            Whether to use several processes. By default, the configuration decides.
        progress : bool, optional
            Whether to show progress bars. By default, the configuration decides.

        Returns
        -------
        CauseEffectStructure
            The structure. Its ``big_phi`` is Φ (Albantakis et al. 2023, Eq. 57).

        Raises
        ------
        ValueError
            If a result that you supply was computed for another system or with other
            settings, or if ``distinctions`` and ``scope`` are combined.
        ~pyphi.exceptions.StateUnreachableError
            If no previous state can lead to the system's state under the version of IIT
            that is used.

        Notes
        -----
        Only the distinctions that agree with the state specified by the system are part
        of the structure.

        Under IIT 3.0, the structure has no relations and no Φ in this sense.
        """
        from pyphi.cache.disk import maybe_disk_cached
        from pyphi.conf import config
        from pyphi.formalism import FORMALISM_REGISTRY

        options = _given(
            sia=sia, distinctions=distinctions, scope=self._normalize_scope(scope)
        )

        def _compute() -> Any:
            if not allow_unverified and (
                (sia is not None and getattr(sia, "search_domain", None) != "configured")
                or any(
                    item is not None
                    and getattr(item, "system_fingerprint", None) is None
                    for item in (sia, distinctions)
                )
            ):
                self._check_precomputed(sia=sia, distinctions=distinctions)
                raise ValueError(
                    "Precomputed input has an unverified system identity or "
                    "a restricted search domain. Recompute it or pass "
                    "allow_unverified=True to use this input intentionally."
                )
            version = config.formalism.iit.version
            if version == "IIT_3_0":
                from pyphi.formalism.iit3 import ces

                return ces(self, **options)
            return FORMALISM_REGISTRY[version].build_ces(self, **options)

        with self._analysis_context(formalism, parallel=parallel, progress=progress):
            result = maybe_disk_cached(self, "ces", options, _compute)
            if getattr(result.distinctions, "resolution_method", None) == "greedy":
                result.distinctions.check_composition()
            return result

    def _normalize_scope(self, scope: Any) -> Any:
        if scope is None:
            return None
        from pyphi.scope import _normalize_scope

        return _normalize_scope(scope, self.unit_labels)

    @overload
    def distinctions(
        self,
        *,
        formalism: Any = None,
        congruent: Literal[True],
        scope: Any = None,
        parallel: bool | None = None,
        progress: bool | None = None,
    ) -> ResolvedDistinctions: ...

    @overload
    def distinctions(
        self,
        *,
        formalism: Any = None,
        congruent: bool = False,
        scope: Any = None,
        parallel: bool | None = None,
        progress: bool | None = None,
    ) -> Distinctions: ...

    def distinctions(
        self,
        *,
        formalism: Any = None,
        congruent: bool = False,
        scope: Any = None,
        parallel: bool | None = None,
        progress: bool | None = None,
    ) -> Distinctions:
        """Compute the distinctions of the system, without its relations or φₛ.

        Parameters
        ----------
        formalism : str, optional
            An earlier version of IIT to use for this call, as in :func:`pyphi.analyze`.
        congruent : bool, optional
            Whether to keep only the distinctions that agree with the state specified by
            the system, as in the cause-effect structure. The default is ``False``,
            unlike in ``pyphi.analyze(..., compute="distinctions")``.
        scope : CESScope, optional
            The mechanisms and purviews to evaluate. By default, all of them.
        parallel : bool, optional
            Whether to use several processes. By default, the configuration decides.
        progress : bool, optional
            Whether to show progress bars. By default, the configuration decides.

        Returns
        -------
        Distinctions
            The irreducible distinctions. With ``congruent=True``, the same as in
            :meth:`ces`, unless several states tie for the state that the system
            specifies. In that case, all distinctions are returned.

        Notes
        -----
        Without ``congruent=True``, the number of distinctions and the sum of their φ
        are upper bounds for those of the cause-effect structure. They can be far from
        it: a structure can be empty although every mechanism has a cause and an effect.
        """
        from pyphi.conf import config as _config

        if not isinstance(congruent, bool):
            raise TypeError(f"congruent must be a bool; got {type(congruent).__name__}")
        resolved_scope = self._normalize_scope(scope)
        with self._analysis_context(formalism, parallel=parallel, progress=progress):
            if congruent and _config.formalism.iit.version != "IIT_3_0":
                from pyphi.formalism.iit4 import congruent_distinctions
                from pyphi.measures.distribution import resolve_mechanism_measure

                return congruent_distinctions(
                    self,
                    specification_measure=resolve_mechanism_measure(
                        _config.formalism.iit.specification_measure
                    ),
                    scope=resolved_scope,
                )
            from pyphi.formalism import all_distinctions

            distinctions = all_distinctions(self, scope=resolved_scope)
            if congruent:
                from pyphi.models.distinctions import ResolvedDistinctions

                return ResolvedDistinctions(distinctions)
            return distinctions

    def find_mip(
        self, direction: Any, mechanism: Any, purview: Any, **kwargs: Any
    ) -> Any:
        """Find the minimum partition of a mechanism and a purview, and φ.

        The settings determine the version of IIT (see :class:`System`).

        Parameters
        ----------
        direction : Direction
            ``Direction.CAUSE`` or ``Direction.EFFECT``.
        mechanism : Sequence of int or str
            The units of the mechanism.
        purview : Sequence of int or str
            The units of the purview.
        **kwargs : Any
            ``partitions``: the partitions to evaluate, instead of all of them.
            ``state``: the :class:`~pyphi.models.state_specification.StateSpecification`
            of the purview to evaluate, instead of the state that the mechanism
            specifies. ``mechanism_measure`` and ``specification_measure``: measures to
            use instead of the configured ones. ``parallel``, ``progress``,
            ``chunksize`` and ``sequential_threshold``: how to divide the work among
            processes.

        Returns
        -------
        RepertoireIrreducibilityAnalysis
            The partition that makes the least difference, and the difference φ.

        Raises
        ------
        TypeError
            If an option is unknown, or ``state`` has the wrong type.
        ValueError
            If ``direction`` is neither cause nor effect, or a measure is unknown.
        ~pyphi.formalism.base.MeasureNotCompatibleError
            If the version of IIT that is used does not define a measure.
        """
        return self._find_mip("find_mip", direction, mechanism, purview, kwargs)

    def _find_mip(
        self,
        caller: str,
        direction: Any,
        mechanism: Any,
        purview: Any,
        kwargs: dict[str, Any],
    ) -> Any:
        """Check the arguments of a search for the minimum partition, and run it."""
        from pyphi.conf import config as _config
        from pyphi.formalism import find_mip as _find_mip
        from pyphi.measures.distribution import resolve_mechanism_measure

        _reject_unknown(caller, kwargs, *_MIP_OPTIONS)
        direction = validate._coerce_direction(direction)
        kwargs = _mip_options(self, kwargs)
        if _config.formalism.iit.version != "IIT_3_0":
            alphabet_sizes = self.substrate.factored_tpm.alphabet_sizes
            kwargs.setdefault(
                "mechanism_measure",
                resolve_mechanism_measure(
                    _config.formalism.iit.mechanism_phi_measure, alphabet_sizes
                ),
            )
            kwargs.setdefault(
                "specification_measure",
                resolve_mechanism_measure(_config.formalism.iit.specification_measure),
            )
        return _find_mip(self, direction, mechanism, purview, **kwargs)

    def cause_mip(self, mechanism: Any, purview: Any, **kwargs: Any) -> Any:
        """Find the minimum partition of a mechanism's cause over a purview, and φ.

        The settings determine the version of IIT (see :class:`System`).

        Parameters
        ----------
        mechanism : Sequence of int or str
            The units of the mechanism.
        purview : Sequence of int or str
            The units of the purview.
        **kwargs : Any
            The options of :meth:`find_mip`.

        Returns
        -------
        RepertoireIrreducibilityAnalysis
            The partition that makes the least difference, and the difference φ.
        """
        from pyphi.direction import Direction

        return self._find_mip("cause_mip", Direction.CAUSE, mechanism, purview, kwargs)

    def effect_mip(self, mechanism: Any, purview: Any, **kwargs: Any) -> Any:
        """Find the minimum partition of a mechanism's effect over a purview, and φ.

        The settings determine the version of IIT (see :class:`System`).

        Parameters
        ----------
        mechanism : Sequence of int or str
            The units of the mechanism.
        purview : Sequence of int or str
            The units of the purview.
        **kwargs : Any
            The options of :meth:`find_mip`.

        Returns
        -------
        RepertoireIrreducibilityAnalysis
            The partition that makes the least difference, and the difference φ.
        """
        from pyphi.direction import Direction

        return self._find_mip("effect_mip", Direction.EFFECT, mechanism, purview, kwargs)

    def phi_cause_mip(self, mechanism: Any, purview: Any, **kwargs: Any) -> float:
        """Return φ of a mechanism's cause over a purview.

        Parameters
        ----------
        mechanism : Sequence of int or str
            The units of the mechanism.
        purview : Sequence of int or str
            The units of the purview.
        **kwargs : Any
            The options of :meth:`find_mip`.

        Returns
        -------
        float
            φ, which is 0 if the purview is empty.
        """
        from pyphi.direction import Direction

        mip = self._find_mip(
            "phi_cause_mip", Direction.CAUSE, mechanism, purview, kwargs
        )
        return mip.phi if mip else 0

    def phi_effect_mip(self, mechanism: Any, purview: Any, **kwargs: Any) -> float:
        """Return φ of a mechanism's effect over a purview.

        Parameters
        ----------
        mechanism : Sequence of int or str
            The units of the mechanism.
        purview : Sequence of int or str
            The units of the purview.
        **kwargs : Any
            The options of :meth:`find_mip`.

        Returns
        -------
        float
            φ, which is 0 if the purview is empty.
        """
        from pyphi.direction import Direction

        mip = self._find_mip(
            "phi_effect_mip", Direction.EFFECT, mechanism, purview, kwargs
        )
        return mip.phi if mip else 0

    def phi(self, mechanism: Any, purview: Any) -> float:
        """Return the smaller of a mechanism's cause and effect φ over one purview.

        In a distinction, the cause and the effect have purviews of their own. For the φ
        of a distinction, use :meth:`phi_max`.

        Parameters
        ----------
        mechanism : Sequence of int or str
            The units of the mechanism.
        purview : Sequence of int or str
            The units of the purview, for both the cause and the effect.

        Returns
        -------
        float
            The smaller of the two values.
        """
        from pyphi.formalism import phi as _phi

        return _phi(self, mechanism, purview)

    def _coerce_units(self, nodes: Any) -> tuple[int, ...]:
        """Return the sorted indices of units given by index or label.

        Raises ``TypeError`` for ``None``, and ``ValueError`` for a unit that does not
        exist or occurs twice.
        """
        return coerce_units(self.substrate, nodes)

    def _coerce_pair(
        self, mechanism: Any, purview: Any, *states: Any
    ) -> tuple[Any, ...]:
        """Return the sorted indices of a mechanism and a purview, and their states.

        The first state is the mechanism's and the others are the purview's. They are
        put in the order of the sorted indices. ``None`` stands for a state that is not
        given.
        """
        if not states:
            return unit_pair(self._coerce_units, mechanism, purview)
        if mechanism is purview:
            units, *ordered = self._coerce_with_states(mechanism, *states)
            return units, units, *ordered
        mechanism, state = self._coerce_with_states(mechanism, states[0])
        if len(states) == 1:
            return mechanism, self._coerce_units(purview), state
        purview, *ordered = self._coerce_with_states(purview, *states[1:])
        return mechanism, purview, state, *ordered

    def _coerce_with_states(self, nodes: Any, *states: Any) -> tuple[Any, ...]:
        """Return the sorted indices of some units, and their states in that order."""
        if nodes is not None and not isinstance(nodes, (tuple, list, np.ndarray, str)):
            nodes = tuple(nodes)  # an iterator would be consumed below
        units = self._coerce_units(nodes)
        if all(state is None for state in states):
            return (units, *states)
        if type(nodes) is tuple and nodes == units:
            given = units
            order = None
        else:
            given = tuple(self._coerce_units((node,))[0] for node in nodes)
            order = sorted(range(len(given)), key=given.__getitem__)
        sizes = self.substrate.factored_tpm.alphabet_sizes
        ordered = []
        for state in states:
            if state is None:
                ordered.append(None)
            else:
                indices = validate.state_indices(state)
                validate.unit_states(indices, sizes, given)
                if order is not None:
                    indices = tuple(indices[i] for i in order)
                ordered.append(indices)
        return (units, *ordered)

    def find_mice(self, direction: Any, mechanism: Any, **kwargs: Any) -> Any:
        """Find the cause or effect of a mechanism: the purview with the largest φ.

        The settings determine the version of IIT (see :class:`System`).

        Parameters
        ----------
        direction : Direction
            ``Direction.CAUSE`` for :meth:`mic`, or ``Direction.EFFECT`` for
            :meth:`mie`.
        mechanism : Sequence of int or str
            The units of the mechanism.
        **kwargs : Any
            ``purviews``: the purviews to consider. By default, all of them.

        Returns
        -------
        MaximallyIrreducibleCause or MaximallyIrreducibleEffect
            The cause or effect.
        """
        from pyphi.formalism import find_mice as _find_mice

        _reject_unknown("find_mice", kwargs, "purviews")
        direction = validate._coerce_direction(direction)
        return _find_mice(self, direction, mechanism, **kwargs)

    def mic(self, mechanism: Any, *, purviews: Any = None) -> Any:
        """Find the cause of a mechanism: the purview with the largest cause φ.

        The settings determine the version of IIT (see :class:`System`).

        Parameters
        ----------
        mechanism : Sequence of int or str
            The units of the mechanism.
        purviews : Iterable of Sequence of int or str, optional
            The purviews to consider. By default, all sets of the system's units. In
            either case, only :meth:`potential_purviews` are evaluated.

        Returns
        -------
        MaximallyIrreducibleCause
            The cause, with its purview, the state that the mechanism specifies, the
            minimum partition and φ.

        Raises
        ------
        ValueError
            If a unit does not exist or is given twice.
        """
        from pyphi.formalism import mic as _mic

        return _mic(self, mechanism, purviews=purviews)

    def mie(self, mechanism: Any, *, purviews: Any = None) -> Any:
        """Find the effect of a mechanism: the purview with the largest effect φ.

        The settings determine the version of IIT (see :class:`System`).

        Parameters
        ----------
        mechanism : Sequence of int or str
            The units of the mechanism.
        purviews : Iterable of Sequence of int or str, optional
            The purviews to consider. By default, all sets of the system's units. In
            either case, only :meth:`potential_purviews` are evaluated.

        Returns
        -------
        MaximallyIrreducibleEffect
            The effect, with its purview, the state that the mechanism specifies, the
            minimum partition and φ.

        Raises
        ------
        ValueError
            If a unit does not exist or is given twice.
        """
        from pyphi.formalism import mie as _mie

        return _mie(self, mechanism, purviews=purviews)

    def phi_max(self, mechanism: Any) -> float:
        """Return φ_d of a mechanism, the smaller of its cause φ and its effect φ.

        The settings determine the version of IIT (see :class:`System`).

        Parameters
        ----------
        mechanism : Sequence of int or str
            The units of the mechanism.

        Returns
        -------
        float
            φ_d. If it is 0, the mechanism does not specify a distinction.
        """
        from pyphi.formalism import phi_max as _phi_max

        return _phi_max(self, mechanism)

    def distinction(self, mechanism: Any) -> Any:
        """Compute what a mechanism specifies: its cause and its effect.

        The settings determine the version of IIT (see :class:`System`).

        Parameters
        ----------
        mechanism : Sequence of int or str
            The units of the mechanism.

        Returns
        -------
        Distinction
            The cause, the effect and φ_d, which is the smaller of their two values. If
            φ_d is 0, the mechanism does not contribute to the system's structure.
        """
        from pyphi.formalism import distinction as _distinction

        return _distinction(self, self._coerce_units(mechanism))

    def all_distinctions(
        self,
        *,
        formalism: Any = None,
        scope: Any = None,
        parallel: bool | None = None,
        progress: bool | None = None,
    ) -> Any:
        """Compute all distinctions, whether or not they agree with the system's state.

        The same as :meth:`distinctions` with ``congruent=False``.

        Parameters
        ----------
        formalism, scope, parallel, progress : optional
            As for :meth:`distinctions`.

        Returns
        -------
        Distinctions
            The irreducible distinctions.
        """
        return self.distinctions(
            formalism=formalism, scope=scope, parallel=parallel, progress=progress
        )

    def evaluate_partition(
        self,
        direction: Any,
        mechanism: Any,
        purview: Any,
        partition: Any,
        **kwargs: Any,
    ) -> Any:
        """Evaluate one partition of a mechanism and a purview.

        Parameters
        ----------
        direction : Direction
            ``Direction.CAUSE`` or ``Direction.EFFECT``.
        mechanism : Sequence of int or str
            The units of the mechanism.
        purview : Sequence of int or str
            The units of the purview.
        partition : JointPartition
            The partition.
        **kwargs : Any
            ``state``: the :class:`~pyphi.models.state_specification.StateSpecification`
            of the purview, which IIT 4.0 requires. See
            :func:`pyphi.formalism.queries.evaluate_partition` for the others.

        Returns
        -------
        RepertoireIrreducibilityAnalysis
            The analysis for this partition. Its ``phi`` is the difference that the
            partition makes.
        """
        from pyphi.formalism import evaluate_partition as _evaluate_partition

        if isinstance(kwargs.get("state"), (tuple, list, np.ndarray)):
            from pyphi.conf import config as _config

            if _config.formalism.iit.version != "IIT_3_0":
                raise TypeError("state must be a StateSpecification")
            mechanism, purview, _, kwargs["state"] = self._coerce_pair(
                mechanism, purview, None, kwargs["state"]
            )
        else:
            mechanism, purview = self._coerce_pair(mechanism, purview)
        return _evaluate_partition(
            self,
            direction,
            mechanism,
            purview,
            partition,
            **kwargs,
        )

    def potential_purviews(self, direction: Any, mechanism: Any, **kwargs: Any) -> Any:
        """Return the candidates for the purview of a mechanism's cause or effect.

        Purviews are left out if their connections with the mechanism fall into separate
        groups. They can't be the best: φ is zero, or a purview unit has no connection
        with the mechanism and φ is at least as large without it.

        Parameters
        ----------
        direction : Direction
            ``Direction.CAUSE`` or ``Direction.EFFECT``.
        mechanism : Sequence of int or str
            The units of the mechanism.
        **kwargs : Any
            ``purviews``: consider only these purviews. ``max_order``: consider only
            purviews of at most this many units. ``purview_indices``: consider only
            purviews of these units.

        Returns
        -------
        tuple[tuple[int, ...], ...]
            The purviews, as unit indices, ordered by size.
        """
        from pyphi.core import repertoire_algebra as ra

        if kwargs.get("purviews") is None:
            mechanism = self._coerce_units(mechanism)
        else:
            from pyphi.formalism.queries import _mechanism_and_purviews

            mechanism, kwargs["purviews"] = _mechanism_and_purviews(
                self, mechanism, kwargs["purviews"]
            )
        return ra.potential_purviews(self, direction, mechanism, **kwargs)

    def indices2units(self, indices: Any) -> Any:
        """Return the units that have the given indices, with their current states.

        Parameters
        ----------
        indices : Sequence of int
            Indices of units of the system.

        Returns
        -------
        tuple of UnitState
            The units, in the same order.
        """
        from pyphi.core import repertoire_algebra as ra

        return ra.indices2units(self, self.unit_labels._ordered_indices(indices))

    # ---- cache surface + serialization ----

    def cache_info(self) -> dict[str, Any]:
        """Return how many repertoires and related results are cached, for all systems.

        Returns
        -------
        dict[str, Any]
            The statistics of each cache.
        """
        from pyphi.core import repertoire_algebra as ra

        return ra.cache_info()

    def clear_caches(self) -> None:
        """Delete the cached repertoires and related results of this system."""
        from pyphi.core import repertoire_algebra as ra

        ra.clear_caches(self)


def _subset(self: System) -> UnitIndices:
    """The indices of the system's units, the same as ``unit_indices``."""
    return self.unit_indices


# ``subset`` is the constructor's spelling of ``unit_indices``. Reading it
# back gives the resolved units, so ``dataclasses.replace`` and
# ``copy.replace`` keep a system's units. This replaces the InitVar default
# the dataclass leaves behind as a class attribute.
System.subset = property(_subset)  # pyright: ignore[reportAttributeAccessIssue]


_dataclass_init = System.__init__


@wraps(_dataclass_init)
def _init(self: System, *args: Any, **kwargs: Any) -> None:
    # Point a ported ``Subsystem(network, state, nodes)`` call at the
    # keyword-only ``subset`` instead of a bare argument-count error.
    # ``wraps`` keeps the dataclass signature for help(), inspect and Sphinx.
    old = [
        name
        for name in ("indices", "nodes", "node_indices", "unit_indices")
        if name in kwargs
    ]
    if len(args) > 2 or old:
        given = f"keyword argument {old[0]!r}" if old else "a third positional argument"
        raise TypeError(
            f"{type(self).__name__}() got {given}; pass the units of the "
            "candidate system as the keyword-only subset=..."
        )
    _dataclass_init(self, *args, **kwargs)


System.__init__ = _init
