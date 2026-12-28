"""System value type — ``(Substrate, state, node_subset, partition)``.

A System is the unit of analysis for IIT: a substrate evaluated in a specific
state over a specific subset of its nodes, optionally with a partition
applied. Immutable, hashable. The partition is a constructor argument
(default :class:`NullCut`, i.e. no edges severed), not a hidden mode.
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
    """Return the options a caller set, dropping those left at ``None``."""
    return {name: value for name, value in options.items() if value is not None}


# The options the mechanism-level MIP queries accept, besides the parallel
# options below.
_MIP_OPTIONS = ("partitions", "state", "mechanism_measure", "specification_measure")

# The parallel options the mechanism-level queries accept. The other options
# of :func:`pyphi.parallel.map_reduce` (reduce and short-circuit hooks) can
# change the result, so they are not part of the public signature.
_PARALLEL_OPTIONS = ("parallel", "progress", "chunksize", "sequential_threshold")


def _reject_unknown(caller: str, kwargs: Any, *names: str) -> None:
    from pyphi.conf import reject_unknown_kwargs

    reject_unknown_kwargs(f"System.{caller}", kwargs, [*names, *_PARALLEL_OPTIONS])


def _mip_options(system: Any, kwargs: dict[str, Any]) -> dict[str, Any]:
    """Check and resolve the options of a mechanism-level MIP query.

    Measure names resolve to measures, a measure the active version of IIT
    does not define raises :class:`~pyphi.formalism.base.MeasureNotCompatibleError`,
    and ``state`` must be a specified state.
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
    """Return the measure a name or measure argument stands for."""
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
    """A substrate evaluated in a specific state over a node subset, with partition.

    A state contains one value per substrate unit, in substrate order.
    Integer state alphabets use their declared labels, including reordered
    or nonzero-based alphabets. String alphabets accept labels or positional
    indices. The stored ``state`` contains indices and can be passed directly
    to another System. Use :meth:`from_indices` for a bare tuple of indices.

    The keyword-only ``subset`` argument gives the units of the candidate
    system, by index or label; ``None`` uses every unit of the substrate.
    The resolved units are the ``unit_indices`` attribute.

    The ``external_indices`` field specifies which substrate units are the
    background when computing repertoires. When ``None`` (the default), it
    resolves in ``__post_init__`` to ``substrate - unit_indices``, the
    background units W = U \\ S, which under the default convention are
    causally marginalized conditional on the current state (Albantakis et al.
    2023, Eqs. 3-4). An explicit override (used by
    ``TransitionSystem`` for actual-causation analysis) may overlap with
    ``unit_indices``.

    The ``background_conditioning`` field pins this System to one
    cause-side background convention. ``None`` (the default) resolves
    ``config.formalism.iit.background_conditioning`` at compute time.

    The ``background_state`` field supplies the state at which external
    units are conditioned, when that differs from ``state``. ``None``
    (the default) conditions them at ``state``. Used by
    ``TransitionSystem`` for actual causation, where the cause direction
    evaluates mechanisms against the observed after-state while the
    background is fixed at the observed before-state.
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
        """Build a system from positional state and background-state indices."""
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
        """Evaluate this system's state and subset on the inactivated substrate.

        The fixed input values follow :meth:`Substrate.inactivate`. The
        resulting system undergoes the usual state reachability check.
        """
        return replace(self, substrate=self.substrate.inactivate(fixed))

    def plot(self, sia: Any = None, **kwargs: Any) -> Any:
        """Plot the system's repertoires alongside those under its minimum partition.

        An optional precomputed SIA or :class:`~pyphi.Analysis` avoids
        repeating the partition search. The plot uses the recorded scientific
        settings and the current display settings.
        Additional options are passed to :func:`pyphi.visualize.plot_repertoires`.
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
        """Raise if the state is unreachable under this system's dynamics, and
        record the background conditioning it was checked under."""
        validate.state_reachable(self)
        object.__setattr__(
            self, "_checked_conditioning", self._resolved_background_conditioning()
        )

    @contextmanager
    def _analysis_context(
        self, formalism: Any = None, **settings: Any
    ) -> Iterator[None]:
        """Apply this system's pin and check reachability under the final settings."""
        with analysis_context(
            formalism, background_conditioning=self.background_conditioning, **settings
        ):
            self._recheck_state()
            yield

    def _check_precomputed(self, *, sia: Any = None, distinctions: Any = None) -> None:
        """Check supplied results against this system and the active settings."""
        if sia is not None:
            from pyphi.formalism._reuse import check_sia

            check_sia(self, sia)
        if distinctions is not None:
            from pyphi.formalism._reuse import check_distinctions

            check_distinctions(self, distinctions)

    def _recheck_state(self) -> None:
        """Check the state again when the background conditioning now in
        effect differs from the one it was checked under.

        Reachability depends on the background conditioning, which the
        active formalism sets unless the System pins it. A System built with
        ``validate_system_states`` off was never checked and is not checked
        here.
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
        """blake2b-256 digest of the label-free system math identity.

        Serializes exactly the components :meth:`__eq__` compares: the substrate
        math fingerprint, the index-coerced state, the node and external indices,
        the partition's mathematical content (``indices`` + ``removed_edges``),
        and the pinned background convention. Used as the repertoire kernel
        cache key so distinct-but-equivalent systems share entries.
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
        """Label-independent mathematical identity, including background and grain."""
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
        """blake2b-192 digest of effective connectivity and unit indices."""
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
        """The system's per-unit display labels (node names), in node order."""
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
        """Return a new System with the given partition applied.

        ``substrate``, ``state``, and ``unit_indices`` are unchanged. The
        cause/effect marginals and state reachability depend only on those
        inputs — the cut enters downstream through the cut connectivity matrix
        when unit factors marginalize out severed inputs — so the marginals are
        materialized on this instance and shared with the new one without
        re-running state validation on every partition.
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
        return self.substrate.unit_labels

    def to_networkx(self, connectivity: str = "inferred") -> Any:
        """Return the substrate's :class:`networkx.DiGraph` with node attributes.

        Each node carries ``state`` and ``in_system``. Edges default to the
        TPM-inferred causal connectivity (``connectivity="declared"`` for the
        declared ``cm``).
        """
        from pyphi import graph

        return graph.system_to_networkx(self, connectivity)

    @cached_property
    def proper_state(self) -> Any:
        return utils.state_of(self.unit_indices, self.state)

    @cached_property
    def _typed_tpm(self) -> Any:
        """The canonical FactoredTPM stored on the substrate."""
        return self.substrate.factored_tpm

    def _resolved_background_conditioning(self) -> str:
        """The cause-side background convention in effect for this System:
        the instance pin when set, else the live config value."""
        if self.background_conditioning is not None:
            return self.background_conditioning
        from pyphi.conf import config as _config

        return _config.formalism.iit.background_conditioning

    @cached_property
    def _cause_tails(self) -> _CauseTails:
        """Unrounded low-probability letters under causal marginalization."""
        return {}

    @cached_property
    def _cause_marginals(self) -> dict[str, CauseMarginals]:
        """Per-convention cause factors, computed on demand."""
        return {}

    @cached_property
    def _proper_cause_marginals(self) -> dict[str, FactoredTPM]:
        """Per-convention restricted cause TPMs, computed on demand."""
        return {}

    @property
    def _background_reference_state(self) -> tuple[int, ...]:
        """The state at which external units are conditioned: the explicit
        ``background_state`` when set, else ``state``."""
        return self.background_state if self.background_state is not None else self.state

    @property
    def cause_marginal(self) -> CauseMarginals:
        """Per-system-unit cause factors under the active background
        convention: the marginalization of Albantakis et al. (2023), Eq. 4, or
        the background conditioned at its observed state
        (``CONDITION_CURRENT_STATE``).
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
        """Forward TPM conditioned on the external units at their observed state."""
        external_state = utils.state_of(
            self.external_indices, self._background_reference_state
        )
        background = dict(zip(self.external_indices, external_state, strict=False))
        return _effect_marginal_factored(self._typed_tpm, background)

    @cached_property
    def proper_effect_marginal(self) -> FactoredTPM:
        """Effect TPM restricted to system units.

        Per system unit ``i`` in ``unit_indices``, the returned FactoredTPM
        carries the forward factor of :attr:`effect_marginal` — the external
        units (``external_indices``) conditioned at the background reference
        state — with all non-system input dims dropped, so the returned
        shape is ``(*system_alphabet, k_i)`` per system output unit.
        Substrate units neither in the system nor external are marginalized
        uniformly (the noise-background convention). The effect-side dual of
        :attr:`proper_cause_marginal`.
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
        """Drop a factor's non-system input dims.

        Non-system axes that are size 1 — conditioned at the background
        state, or marginalized under the weighting of Albantakis et al.
        (2023), Eq. 4 — are squeezed. Non-system axes left free (units
        neither in the system nor external, as under the noise-background
        convention) are marginalized uniformly.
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
        """Cause TPM restricted to system units.

        Per system unit ``i`` in ``unit_indices``, the returned FactoredTPM
        carries the cause factor of :attr:`cause_marginal` — background
        handled per the active convention (the marginalization of Albantakis
        et al. (2023), Eq. 4, or the external units conditioned at the
        background reference state) — with all non-system input dims dropped,
        so the returned shape is ``(*system_alphabet, k_i)`` per system output
        unit.
        Substrate units neither in the system nor external are marginalized
        uniformly (the noise-background convention).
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
        """Build ``proper_cause_marginal`` via compact factors past 63 units."""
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
        return self.partition.apply_cut(self.substrate.cm)

    @cached_property
    def proper_cm(self) -> Any:
        return connectivity.subadjacency(self.cm, self.unit_indices)

    @cached_property
    def connectivity_matrix(self) -> Any:
        return self.cm

    @cached_property
    def partition_indices(self) -> UnitIndices:
        return self.unit_indices

    @cached_property
    def partition_unit_labels(self) -> Any:
        from pyphi.labels import UnitLabels

        if self.partition_indices == self.unit_indices:
            return self.unit_labels
        labels = self.unit_labels.coerce_to_labels(self.partition_indices)
        return UnitLabels(labels, self.partition_indices)

    @cached_property
    def is_partitioned(self) -> bool:
        return not isinstance(self.partition, NullCut)

    @cached_property
    def size(self) -> int:
        return len(self.unit_indices)

    @cached_property
    def tpm_size(self) -> int:
        return self.substrate.size

    @cached_property
    def units(self) -> tuple[Any, ...]:
        """The units of this system in their current states."""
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
        return list(self.partition.all_cut_mechanisms())

    @cached_property
    def _index2unit_by_convention(self) -> dict[str, dict[int, _UnitFactors]]:
        return {}

    @property
    def _index2unit(self) -> dict[int, _UnitFactors]:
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
        from pyphi.core import repertoire_algebra as ra

        return ra.null_distinction(self)

    # ---- repertoire algebra proxies ----

    def cause_repertoire(self, mechanism: Any, purview: Any, **kwargs: Any) -> Any:
        """Return the cause repertoire of a mechanism over a purview.

        The distribution over the purview's previous states that the
        mechanism in its current state specifies (Albantakis et al. 2023,
        Eq. 33).

        Parameters
        ----------
        mechanism : tuple of int or str
            The mechanism's units, as indices or labels, in any order.
        purview : tuple of int or str
            The purview's units, as indices or labels, in any order.
        **kwargs
            State overrides are unsupported. Use :meth:`forward_cause_repertoire`
            for the likelihood of a specified mechanism state.

        Returns
        -------
        numpy.ndarray
            The repertoire, with one axis per substrate unit (size 1 off the
            purview), so axes follow ascending unit order whatever order the
            purview was given in.
        """
        from pyphi.core import repertoire_algebra as ra

        mechanism, purview, state = self._coerce_pair(
            mechanism, purview, kwargs.pop("mechanism_state", None)
        )
        if state is not None:
            kwargs["mechanism_state"] = state
        return ra.cause_repertoire(self, mechanism, purview, **kwargs)

    def effect_repertoire(self, mechanism: Any, purview: Any, **kwargs: Any) -> Any:
        """Return the effect repertoire of a mechanism over a purview.

        The distribution over the purview's next states that the mechanism
        in its current state specifies (Albantakis et al. 2023, Eq. 29).

        Parameters
        ----------
        mechanism : tuple of int or str
            The mechanism's units, as indices or labels, in any order.
        purview : tuple of int or str
            The purview's units, as indices or labels, in any order.
        **kwargs
            ``mechanism_state``: the mechanism's state, in the order of
            ``mechanism``, instead of the system's.

        Returns
        -------
        numpy.ndarray
            The repertoire, with one axis per substrate unit (size 1 off the
            purview), so axes follow ascending unit order whatever order the
            purview was given in.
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
        """Return :meth:`cause_repertoire` or :meth:`effect_repertoire`,
        by ``direction``."""
        from pyphi.direction import Direction

        if direction == Direction.CAUSE:
            return self.cause_repertoire(mechanism, purview, **kwargs)
        if direction == Direction.EFFECT:
            return self.effect_repertoire(mechanism, purview, **kwargs)
        validate._coerce_direction(direction)
        raise AssertionError("unreachable")

    def unconstrained_cause_repertoire(self, purview: Any) -> Any:
        """Return the cause repertoire of the empty mechanism over a purview.

        Parameters
        ----------
        purview : tuple of int or str
            The purview's units, as indices or labels, in any order.
        """
        from pyphi.core import repertoire_algebra as ra

        return ra.unconstrained_cause_repertoire(self, self._coerce_units(purview))

    def unconstrained_effect_repertoire(self, purview: Any) -> Any:
        """Return the effect repertoire of the empty mechanism over a purview.

        Parameters
        ----------
        purview : tuple of int or str
            The purview's units, as indices or labels, in any order.
        """
        from pyphi.core import repertoire_algebra as ra

        return ra.unconstrained_effect_repertoire(self, self._coerce_units(purview))

    def unconstrained_repertoire(self, direction: Any, purview: Any) -> Any:
        """Return the unconstrained cause or effect repertoire, by
        ``direction``."""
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
        """Evaluate a joint partition with a mechanism measure.

        Parameters
        ----------
        direction : Direction
            Cause or effect.
        partition : JointPartition
            The parts of the mechanism and purview.
        mechanism_measure : str or measure
            Measure determining the shape of the result.
        **kwargs
            A composite measure requires ``state``, the purview state in
            ``partition.purview`` order (ascending unit indices). For a
            composite measure in either direction or an effect distribution,
            ``mechanism_state`` overrides the system state in
            ``partition.mechanism`` order (concatenated parts). Both states
            use zero-based positions in each unit's alphabet. The override
            preserves the system's background conditioning.

        Returns
        -------
        float or numpy.ndarray
            The product of the parts' forward probabilities for a composite
            measure, or the product of their repertoires otherwise.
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
        from pyphi.direction import Direction

        return self.expand_repertoire(Direction.CAUSE, repertoire_array, new_purview)

    def expand_effect_repertoire(
        self, repertoire_array: Any, new_purview: Any | None = None
    ) -> Any:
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
        """Return the forward cause repertoire of a mechanism over a purview.

        For each purview state, the probability that it leads to the
        specified mechanism state.

        Parameters
        ----------
        mechanism : tuple of int or str
            The mechanism's units, as indices or labels, in any order.
        purview : tuple of int or str
            The purview's units, as indices or labels, in any order.
        purview_state : tuple of int, optional
            One purview state, in the order of ``purview``, to evaluate
            alone. The other entries of the result are NaN.
        mechanism_state : tuple of int, optional
            The mechanism's state in the order of ``mechanism``. Defaults
            to the current state.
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
        """Return the forward effect repertoire of a mechanism over a purview:
        the effect repertoire. Takes the arguments of
        :meth:`effect_repertoire`."""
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
        """Return :meth:`forward_cause_repertoire` or
        :meth:`forward_effect_repertoire`, by ``direction``.

        State entries are zero-based positions in each unit's alphabet,
        in the given unit order. Only the cause direction restricts the
        result to ``purview_state``. Both directions check its positions.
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
        """Return the forward cause repertoire with the mechanism's state
        unconstrained (Albantakis et al. 2023, Eq. 32). Units are given as
        in :meth:`cause_repertoire`."""
        from pyphi.core import repertoire_algebra as ra

        return ra.unconstrained_forward_cause_repertoire(
            self, *self._coerce_pair(mechanism, purview)
        )

    def unconstrained_forward_effect_repertoire(
        self, mechanism: Any, purview: Any
    ) -> Any:
        """Return the forward effect repertoire with the mechanism's state
        unconstrained. Units are given as in :meth:`effect_repertoire`."""
        from pyphi.core import repertoire_algebra as ra

        return ra.unconstrained_forward_effect_repertoire(
            self, *self._coerce_pair(mechanism, purview)
        )

    def unconstrained_forward_repertoire(
        self, direction: Any, mechanism: Any, purview: Any
    ) -> Any:
        """Return the unconstrained forward cause or effect repertoire, by
        ``direction``."""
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
        """Return the probability that a purview state leads to the
        mechanism's state.

        Parameters
        ----------
        mechanism : tuple of int or str
            The mechanism's units, as indices or labels, in any order.
        purview : tuple of int or str
            The purview's units, as indices or labels, in any order.
        purview_state : tuple of int
            Zero-based alphabet positions, in the order of ``purview``.
        mechanism_state : tuple of int, optional
            Zero-based alphabet positions, in the order of ``mechanism``.
            Defaults to its current state.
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
        """Return the probability that a mechanism state leads to a purview state.

        Parameters
        ----------
        mechanism : tuple of int or str
            The mechanism's units, as indices or labels, in any order.
        purview : tuple of int or str
            The purview's units, as indices or labels, in any order.
        purview_state : tuple of int
            Zero-based alphabet positions, in the order of ``purview``.
        mechanism_state : tuple of int, optional
            Zero-based alphabet positions, in the order of ``mechanism``.
            Defaults to its current state.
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
        """Return :meth:`forward_cause_probability` or
        :meth:`forward_effect_probability`, by ``direction``.

        Supply zero-based alphabet positions in the given order of each
        unit set, including when a unit has integer state labels.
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
        """The options of an information query, with the measure resolved.

        Any option but ``repertoire_distance`` and ``state`` raises
        ``TypeError``. A measure name resolves to its measure. Without an
        explicit measure the configured ``mechanism_phi_measure`` is used,
        which only IIT 3.0 defines for these quantities; under another
        version of IIT that raises ``TypeError``.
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
        """Pair a stateful distance's state with the given purview order."""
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
        """Return the distance between the cause repertoire and the
        unconstrained one. Units are given as in :meth:`cause_repertoire`;
        ``repertoire_distance`` names the distance (IIT 3.0's by default)."""
        from pyphi.core import repertoire_algebra as ra

        return self._info(ra.cause_info, mechanism, purview, kwargs)

    def effect_info(self, mechanism: Any, purview: Any, **kwargs: Any) -> float:
        """Return the distance between the effect repertoire and the
        unconstrained one. Units are given as in :meth:`effect_repertoire`;
        ``repertoire_distance`` names the distance (IIT 3.0's by default)."""
        from pyphi.core import repertoire_algebra as ra

        return self._info(ra.effect_info, mechanism, purview, kwargs)

    def cause_effect_info(self, mechanism: Any, purview: Any, **kwargs: Any) -> float:
        """Return the smaller of :meth:`cause_info` and :meth:`effect_info`."""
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
        """Return the state a mechanism specifies over a purview.

        The specified state is the purview state of maximal intrinsic
        specification (Mayner et al. 2026, Eq. 12).

        Parameters
        ----------
        direction : Direction
            Cause or effect.
        mechanism : tuple[int, ...]
            The mechanism's node indices.
        purview : tuple[int, ...]
            The purview's node indices.
        specification_measure : str or measure
            The measure of intrinsic specification maximized over the purview
            states: a name that ``config.formalism.iit.specification_measure``
            accepts, or the measure
            :func:`~pyphi.measures.distribution.resolve_mechanism_measure`
            returns for one.
        **kwargs
            Passed to
            :func:`pyphi.core.repertoire_algebra.intrinsic_specification`;
            ``states`` restricts the candidate purview states. Each entry
            is a zero-based position in the corresponding unit's alphabet,
            in the order of ``purview``. Integer labels are resolved only
            when constructing a system from labels.

        Returns
        -------
        StateSpecification
            The specified state and its intrinsic specification. States that
            tie with it within ``config.numerics.precision`` are on its
            ``ties``.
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
        """Return the system irreducibility analysis of this system.

        Parameters
        ----------
        formalism : str, mapping, or None, optional
            The version of IIT, selected as by :func:`pyphi.analyze`, for
            this call only. ``None`` uses the active configuration.
        system_state : SystemStateSpecification, optional
            The system's specified state, when already computed. It must be
            the specification the analysis would itself compute. IIT 4.0
            checks the directions, units and alphabet positions of the
            requested states and their ties. You remain responsible for
            their optimality. Supplying this
            argument bypasses the disk result cache, so a non-canonical state
            cannot enter the plain ``sia()`` result.
        partitions : iterable, optional
            The system partitions to evaluate, in place of those the
            partition scheme generates.
        partition_scheme : str, optional
            The system partition scheme. ``None`` uses
            ``config.formalism.iit.system_partition_scheme``.
        directions : iterable of Direction, optional
            One or both of ``Direction.CAUSE`` and ``Direction.EFFECT``,
            without duplicates. ``None`` computes both. A one-direction
            search ignores the other side of a supplied ``system_state``.
        system_measure : str or measure, optional
            The system φ measure, in place of
            ``config.formalism.iit.system_phi_measure``: a name that option
            accepts, such as ``"GENERALIZED_INTRINSIC_DIFFERENCE"``, or the
            measure :func:`~pyphi.measures.distribution.resolve_system_measure`
            returns for one. Selecting a different IIT 4.0 system measure
            selects its matching version (2023 or 2026) for this call,
            keeping the other settings.
        specification_measure : str or measure, optional
            The measure of intrinsic specification, in place of
            ``config.formalism.iit.specification_measure``: a name that option
            accepts, or the measure
            :func:`~pyphi.measures.distribution.resolve_mechanism_measure`
            returns for one.
        parallel : bool or None, optional
            Evaluate the partitions in parallel. ``None`` defers to
            ``config.infrastructure.parallel_partition_evaluation``.
        progress : bool or None, optional
            Show a progress bar. ``None`` defers to the configuration.

        Returns
        -------
        SystemIrreducibilityAnalysis
            The analysis and its effective settings in ``result.config``.

        Raises
        ------
        TypeError
            Under IIT 3.0, if any option other than ``parallel`` or
            ``progress`` is given: that version has no specified states,
            partition schemes or system measures to set. Also if a measure
            is neither a name nor a measure object.
        ValueError
            If a measure or partition scheme is unknown, the direction
            selection is invalid, or a supplied state is incompatible.
        ~pyphi.exceptions.StateUnreachableForwardsError
            If the state is unreachable under the background conditioning of
            the formalism in effect for the call, as :func:`pyphi.analyze`
            would raise. Not raised for a System built with
            ``config.infrastructure.validate_system_states`` off.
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
        """Return the cause-effect structure of this system (Eq. 57).

        The result is a :class:`CauseEffectStructure`: the distinctions plus
        their relations.

        Parameters
        ----------
        formalism : str, mapping, or None, optional
            The version of IIT, selected as by :func:`pyphi.analyze`, for
            this call only. ``None`` uses the active configuration.
        sia : SystemIrreducibilityAnalysis, optional
            The system's analysis, when already computed. Its specified
            state resolves the distinctions' congruence. An IIT 4.0
            analysis must cover both directions.
        distinctions : Distinctions, optional
            The system's distinctions, when already computed. Use unfiltered
            :meth:`distinctions` to compare alternative specified states.
            A filtered collection can have lost mechanisms needed by another
            state. The result retains the collection's scope for reporting.
            Pass ``scope=`` directly to compute a certifiable lower bound.
        allow_unverified : bool, optional
            Accept an older or manually supplied result without a system
            fingerprint, or an explicitly restricted system search. Known
            incompatibilities are still rejected.
        scope : CESScope, optional
            Restrict which mechanisms and purviews are evaluated (see
            :class:`~pyphi.scope.CESScope`). Cannot be combined with
            precomputed ``distinctions``.
        parallel : bool or None, optional
            Run the computation in parallel; ``None`` follows the
            configuration.
        progress : bool or None, optional
            Show progress bars; ``None`` follows
            ``config.infrastructure.progress_bars``.

        Returns
        -------
        CauseEffectStructure
            The cause-effect structure under the selected formalism.

        Raises
        ------
        ValueError
            If a supplied result conflicts with the requested scientific
            settings, units or states, or if both ``distinctions`` and
            ``scope`` are given.
        ~pyphi.exceptions.StateUnreachableForwardsError
            If the state is unreachable under the background conditioning of
            the formalism in effect for the call, as :func:`pyphi.analyze`
            would raise. Not raised for a System built with
            ``config.infrastructure.validate_system_states`` off.

        Notes
        -----
        Reuse checks the analysis's units and state, the distinctions'
        mechanisms, purviews and mechanism states, and the available
        settings and congruence state. The system fingerprint includes dynamics
        and background state. Older files can lack some of these records.
        The search strategy may differ between stages, for example when
        combining an upper-bound system search with exact distinctions.

        For results computed under an earlier version of IIT (see
        :doc:`/howto/earlier-versions`): IIT 3.0 has no relations, so under it
        the CES holds the distinctions and an empty
        :class:`~pyphi.relations.NullRelations`.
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
        """Return the :class:`Distinctions` of this system.

        The set of irreducible cause-effect distinctions specified by
        mechanisms in the system, without the relations that bind them.

        Parameters
        ----------
        formalism : str, mapping, or None, optional
            The version of IIT for this call, as in :func:`pyphi.analyze`.
        congruent : bool
            Filter to the distinctions congruent with the system's specified
            state, as the cause-effect structure does, but without the
            system-partition search. ``analyze(..., compute="distinctions")``
            returns this filtered set. The result is a
            :class:`~pyphi.models.distinctions.ResolvedDistinctions` equal to
            ``ces().distinctions`` when the specified state is untied, and
            the unfiltered
            :class:`~pyphi.models.distinctions.UnresolvedDistinctions` when it
            ties (see
            :func:`~pyphi.formalism.iit4.congruent_distinctions`).
        scope : CESScope, optional
            Restrict which mechanisms and purviews are evaluated (see
            :class:`~pyphi.scope.CESScope`).
        parallel : bool or None, optional
            Evaluate distinctions in parallel; ``None`` follows the
            configuration.
        progress : bool or None, optional
            Show progress bars; ``None`` follows
            ``config.infrastructure.progress_bars``.

        Notes
        -----
        The result records its settings in ``config``. Keep the unfiltered
        collection to reuse across tied system states with :meth:`ces`.

        Congruence filtering can remove every distinction — a system whose
        mechanisms specify states incongruent with the system's own has a
        nonempty unfiltered set and an empty cause-effect structure. The
        unfiltered count and Σφ_d are therefore upper bounds, not estimates.

        For results computed under an earlier version of IIT (see
        :doc:`/howto/earlier-versions`): IIT 3.0 has no tied specified states,
        so its distinctions are congruent as computed.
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
        """Return the minimum partition for a mechanism over a purview.

        Parameters
        ----------
        direction : Direction
            ``Direction.CAUSE`` or ``Direction.EFFECT``.
        mechanism : tuple[int, ...]
            The mechanism's node indices.
        purview : tuple[int, ...]
            The purview's node indices.
        **kwargs
            ``partitions``: the mechanism partitions to search (default:
            every partition of the configured scheme). ``state``: the
            specified state (a
            :class:`~pyphi.models.state_specification.StateSpecification`)
            to evaluate at, instead of searching the specified states.
            ``mechanism_measure`` and ``specification_measure``: a measure
            name or a measure, overriding the configuration. ``parallel``,
            ``progress``, ``chunksize`` and ``sequential_threshold`` tune the
            parallel evaluation of the partitions.

        Returns
        -------
        RepertoireIrreducibilityAnalysis
            The minimum partition and its φ.

        Raises
        ------
        TypeError
            If an option is not one of these, or ``state`` is not a
            specified state.
        ValueError
            If ``direction`` is neither cause nor effect, or a measure name
            is not registered.
        ~pyphi.formalism.base.MeasureNotCompatibleError
            If a measure is not defined by the active version of IIT.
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
        """Return the minimum partition of a mechanism's cause over a purview.

        Takes the options of :meth:`find_mip`.
        """
        from pyphi.direction import Direction

        return self._find_mip("cause_mip", Direction.CAUSE, mechanism, purview, kwargs)

    def effect_mip(self, mechanism: Any, purview: Any, **kwargs: Any) -> Any:
        """Return the minimum partition of a mechanism's effect over a purview.

        Takes the options of :meth:`find_mip`.
        """
        from pyphi.direction import Direction

        return self._find_mip("effect_mip", Direction.EFFECT, mechanism, purview, kwargs)

    def phi_cause_mip(self, mechanism: Any, purview: Any, **kwargs: Any) -> float:
        """Return the φ of :meth:`cause_mip`, or 0 when it is null.

        Takes the options of :meth:`find_mip`.
        """
        from pyphi.direction import Direction

        mip = self._find_mip(
            "phi_cause_mip", Direction.CAUSE, mechanism, purview, kwargs
        )
        return mip.phi if mip else 0

    def phi_effect_mip(self, mechanism: Any, purview: Any, **kwargs: Any) -> float:
        """Return the φ of :meth:`effect_mip`, or 0 when it is null.

        Takes the options of :meth:`find_mip`.
        """
        from pyphi.direction import Direction

        mip = self._find_mip(
            "phi_effect_mip", Direction.EFFECT, mechanism, purview, kwargs
        )
        return mip.phi if mip else 0

    def phi(self, mechanism: Any, purview: Any) -> float:
        """Return the φ of a mechanism over one purview.

        φ is the smaller of the cause and effect φ at their minimum
        partitions, both evaluated over ``purview``.

        Parameters
        ----------
        mechanism : tuple[int, ...]
            The mechanism's node indices.
        purview : tuple[int, ...]
            The purview's node indices.

        Returns
        -------
        float
            The mechanism's φ over ``purview``.
        """
        from pyphi.formalism import phi as _phi

        return _phi(self, mechanism, purview)

    def _coerce_units(self, nodes: Any) -> tuple[int, ...]:
        """Sorted node indices for ``nodes``, given as indices or labels.

        Raises ``TypeError`` for ``None`` and ``ValueError`` for an unknown
        label, an index outside the substrate, or a unit named twice.
        """
        return coerce_units(self.substrate, nodes)

    def _coerce_pair(
        self, mechanism: Any, purview: Any, *states: Any
    ) -> tuple[Any, ...]:
        """Sort both sets of units, consuming a shared iterator only once.

        When states are supplied, the first goes with the mechanism and
        the rest with the purview. Use None for an unspecified state.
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
        """Sorted node indices for ``nodes``, and each of ``states`` (given in
        the order of ``nodes``, or None) reordered to match them."""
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
        from pyphi.formalism import find_mice as _find_mice

        _reject_unknown("find_mice", kwargs, "purviews")
        direction = validate._coerce_direction(direction)
        return _find_mice(self, direction, mechanism, **kwargs)

    def mic(self, mechanism: Any, *, purviews: Any = None) -> Any:
        """Return the maximally irreducible cause of a mechanism.

        Parameters
        ----------
        mechanism : tuple
            The mechanism's units, as node indices or labels in any order.
        purviews : iterable of tuple, optional
            The candidate purviews to search, each as node indices or labels
            in any order. Candidates outside this system or reducible by its
            connectivity are skipped. ``None`` searches every purview of the
            system that the connectivity does not rule out.

        Returns
        -------
        MaximallyIrreducibleCause
            The cause purview of maximal φ, with its minimum partition
            and specified state.

        Raises
        ------
        ValueError
            If the mechanism or a purview names an unknown label or an index
            outside the substrate, or names a unit more than once.
        """
        from pyphi.formalism import mic as _mic

        return _mic(self, mechanism, purviews=purviews)

    def mie(self, mechanism: Any, *, purviews: Any = None) -> Any:
        """Return the maximally irreducible effect of a mechanism.

        Parameters
        ----------
        mechanism : tuple
            The mechanism's units, as node indices or labels in any order.
        purviews : iterable of tuple, optional
            The candidate purviews to search, each as node indices or labels
            in any order. Candidates outside this system or reducible by its
            connectivity are skipped. ``None`` searches every purview of the
            system that the connectivity does not rule out.

        Returns
        -------
        MaximallyIrreducibleEffect
            The effect purview of maximal φ, with its minimum partition
            and specified state.

        Raises
        ------
        ValueError
            If the mechanism or a purview names an unknown label or an index
            outside the substrate, or names a unit more than once.
        """
        from pyphi.formalism import mie as _mie

        return _mie(self, mechanism, purviews=purviews)

    def phi_max(self, mechanism: Any) -> float:
        from pyphi.formalism import phi_max as _phi_max

        return _phi_max(self, mechanism)

    def distinction(self, mechanism: Any) -> Any:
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
        """Return all irreducible distinctions of this system (unfiltered).

        Accepts the same ``formalism``, ``scope``, ``parallel``, and ``progress``
        options as :meth:`distinctions`.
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
        from pyphi.core import repertoire_algebra as ra

        return ra.indices2units(self, self.unit_labels._ordered_indices(indices))

    # ---- cache surface + serialization ----

    def cache_info(self) -> dict[str, Any]:
        from pyphi.core import repertoire_algebra as ra

        return ra.cache_info()

    def clear_caches(self) -> None:
        from pyphi.core import repertoire_algebra as ra

        ra.clear_caches(self)


def _subset(self: System) -> UnitIndices:
    """The units of the system, as passed to ``subset``: ``unit_indices``."""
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
