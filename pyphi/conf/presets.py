"""Canonical IIT formalism presets.

Each preset is a read-only mapping consumable by :meth:`config.override`:

- :data:`iit3` — IIT 3.0 (Oizumi et al. 2014).
- :data:`iit4_2023` — IIT 4.0 (Albantakis et al. 2023).
- :data:`iit4_2026` — IIT 4.0 with the intrinsic-information requirement
  (Mayner, Marshall, Tononi 2026).

Usage::

    from pyphi import config, iit3

    with config.override(**iit3):
        ...  # computations use the IIT 3.0 formalism

A preset specifies its formalism sub-namespaces wholesale via
:class:`~pyphi.conf.formalism.IITConfig` and
:class:`~pyphi.conf.formalism.ActualCausationConfig` instances, so
applying a preset resets every field in those sub-namespaces to its
canonical value for that paper, except ``relation_computation``, which
selects how relations are computed rather than their values, and which a
preset leaves as it is. Fields outside the formalism layer (e.g.
``precision``) appear as additional top-level keys when the paper's
behavior depends on them.

The presets are read-only so that they always describe the published
formalism; ``dict(pyphi.iit3)`` or ``{**pyphi.iit3, ...}`` gives a mutable
copy to apply with :meth:`config.override`.
"""

from __future__ import annotations

from collections.abc import Iterator
from collections.abc import Mapping
from contextlib import AbstractContextManager
from contextlib import nullcontext
from dataclasses import replace
from typing import Any

from pyphi.conf.formalism import ActualCausationConfig
from pyphi.conf.formalism import IITConfig


class _ReadOnlyMapping(Mapping[str, Any]):
    """A mapping that cannot be changed in place but can be pickled and
    copied (``types.MappingProxyType`` can be neither)."""

    __slots__ = ("_data",)

    def __init__(self, data: Mapping[str, Any]) -> None:
        self._data = dict(data)

    def __getitem__(self, key: str) -> Any:
        return self._data[key]

    def __iter__(self) -> Iterator[str]:
        return iter(self._data)

    def __len__(self) -> int:
        return len(self._data)

    def __repr__(self) -> str:
        return repr(self._data)

    def __reduce__(self) -> tuple[Any, ...]:
        return (type(self), (self._data,))


# IIT 3.0 — Oizumi/Albantakis/Tononi 2014. Distribution-distance based.
#
# Tie-resolution paths consulted by the IIT 3.0 code path:
#
#   1. ``mip_tie_resolution`` — mechanism MIP selection
#      (``formalism.queries._find_mip_single_state`` →
#      ``resolve_ties.partitions``). Raw φ argmin per Oizumi 2014.
#   2. ``purview_tie_resolution`` — purview at MICE selection
#      (``resolve_ties.purviews``). ``["PHI", "PURVIEW_SIZE"]``
#      matches the canonical PyPhi 1.x ``pyphi_config_3.0.yml``.
#   3. ``sia_tie_resolution`` — system MIP within a subsystem
#      (``formalism.iit3._sia_map_reduce`` → ``resolve_ties.iit3_sias``).
#      The system MIP minimizes |Φ|, which differs from the signed
#      minimum only for a system-level measure that can be negative
#      (``ces_measure="SUM_SMALL_PHI"``). The strategy listed here then
#      breaks ties among the partitions of minimal |Φ|: raw φ argmin
#      with lex tie-break.
#   4. Cross-subsystem complex selection — hard-coded via
#      ``substrate._iit3_exclusion_cascade`` (no config knob).
#      Multi-candidate cliques are exclusion-postulate failures;
#      IIT 3.0 has no further postulate for escalation.
#
# Knobs that have no effect on the IIT 3.0 code path:
# ``system_phi_measure``, ``specification_measure``,
# ``system_partition_include_total``, ``relation_computation``,
# ``state_tie_resolution`` — guarded out at the call boundary or
# only consumed by 4.0-exclusive code.
# ``distinction_phi_normalization`` is ``"NONE"``: the 3.0 path never reads
# ``RIA.normalized_phi`` for any decision, so this skips the per-RIA division.
# ``shortcircuit_sia`` does NOT gate IIT 3.0's short-circuit logic;
# 3.0's early-exit conditions live in ``iit3._sia`` independent of
# the flag.
iit3: Mapping[str, Any] = _ReadOnlyMapping(
    {
        "iit": IITConfig(
            version="IIT_3_0",
            # Distribution-distance measures used at the mechanism and CES
            # levels. The 2015 EMD-fix in ``_emd`` enforces inter-constellation-
            # only mass flow; see ``pyphi/measures/ces.py:194-213``.
            mechanism_phi_measure="EMD",
            ces_measure="EMD",
            # IIT 3.0's system Φ is the CES-distance, not a 4.0 system
            # measure; pin GID explicitly so the default's
            # ``INTRINSIC_INFORMATION`` requirement is never inherited here.
            system_phi_measure="GENERALIZED_INTRINSIC_DIFFERENCE",
            # IIT 3.0 partition schemes.
            mechanism_partition_scheme="JOINT_BIPARTITION",
            system_partition_scheme="DIRECTED_BIPARTITION",
            # Paper-faithful: a single node with a self-loop does not generate
            # phi by itself.
            single_micro_nodes_with_selfloops_have_phi=False,
            # Two-step purview tie resolution: prefer larger phi, break
            # remaining ties by larger purview. Matches PyPhi 1.x's
            # ``pyphi_config_3.0.yml`` default.
            purview_tie_resolution=["PHI", "PURVIEW_SIZE"],
            mip_tie_resolution=["PHI", "PARTITION_LEX"],
            sia_tie_resolution=["PHI", "PARTITION_LEX"],
            # Paper-faithful: a cut can introduce a new concept; PyPhi does
            # not optimize this away.
            assume_partitions_cannot_create_new_concepts=False,
            distinction_phi_normalization="NONE",
            # Background units are fixed at their observed current state on the
            # cause side (the PyPhi 1.x / post-2014-literature convention), so
            # proper-subset analyses reproduce PyPhi 1.x results. Oizumi et al.
            # (2014) itself fixed them at their actual past state for causes
            # (IIT 4.0, S2 Text). The global default is IIT 4.0 Eq. 4 causal
            # marginalization.
            background_conditioning="CONDITION_CURRENT_STATE",
        ),
        "actual_causation": ActualCausationConfig(
            # PMI is the paper-canonical alpha measure for IIT 3.0 actual
            # causation (Albantakis et al. 2019).
            alpha_measure="PMI",
        ),
        # IIT 3.0 uses precision 6, the tolerance at which its published values
        # were computed.
        "precision": 6,
    }
)

# The measure fields are set explicitly, not left to the ``IITConfig`` dataclass
# defaults: those defaults encode the *default* formalism (IIT 4.0 2026, whose
# ``system_phi_measure`` is ``INTRINSIC_INFORMATION``), so a non-default
# preset that omitted a measure would silently inherit the requirement. A preset is an
# absolute formalism, independent of what the current default happens to be.
iit4_2023: Mapping[str, Any] = _ReadOnlyMapping(
    {
        "iit": IITConfig(
            version="IIT_4_0_2023",
            # IIT 4.0 system φ without the requirement: GID at every level.
            mechanism_phi_measure="GENERALIZED_INTRINSIC_DIFFERENCE",
            system_phi_measure="GENERALIZED_INTRINSIC_DIFFERENCE",
            specification_measure="GENERALIZED_INTRINSIC_DIFFERENCE",
            # System MIP: smallest normalized φ; among partitions whose
            # clamped normalized φ is zero, the most negative unclamped
            # value; then largest raw φ; then lexicographic order.
            sia_tie_resolution=(
                "NORMALIZED_PHI",
                "SIGNED_NORMALIZED_PHI",
                "NEGATIVE_PHI",
                "PARTITION_LEX",
            ),
        ),
        "actual_causation": ActualCausationConfig(),
    }
)

iit4_2026: Mapping[str, Any] = _ReadOnlyMapping(
    {
        "iit": IITConfig(
            version="IIT_4_0_2026",
            mechanism_phi_measure="GENERALIZED_INTRINSIC_DIFFERENCE",
            # System φ applies the intrinsic-information requirement, Eq. 23.
            system_phi_measure="INTRINSIC_INFORMATION",
            specification_measure="GENERALIZED_INTRINSIC_DIFFERENCE",
            # System MIP: smallest normalized φ; among partitions whose
            # clamped normalized φ is zero, the most negative unclamped
            # value; then largest raw φ; then lexicographic order.
            sia_tie_resolution=(
                "NORMALIZED_PHI",
                "SIGNED_NORMALIZED_PHI",
                "NEGATIVE_PHI",
                "PARTITION_LEX",
            ),
        ),
        "actual_causation": ActualCausationConfig(),
    }
)

# Map a formalism version-name string (as stored in
# ``config.formalism.iit.version``) to its preset dict, for callers that select
# a formalism by name (e.g. ``pyphi.sweep``, ``pyphi.analyze``).
by_name: Mapping[str, Mapping[str, Any]] = _ReadOnlyMapping(
    {
        "IIT_3_0": iit3,
        "IIT_4_0_2023": iit4_2023,
        "IIT_4_0_2026": iit4_2026,
    }
)

# Options that choose how a quantity is computed, not its value. Applying a
# preset keeps their current values, so a preset never undoes them.
_STRATEGY_FIELDS = ("relation_computation",)

# Mark each preset's IITConfig so that applying it can be told apart from an
# explicit IITConfig that happens to equal it. The mark is an instance
# attribute outside the dataclass fields: copy, deepcopy and pickle keep it,
# dataclasses.replace() drops it, and equality ignores it.
_PRESET_MARK = "_pyphi_preset"
for _preset in (iit3, iit4_2023, iit4_2026):
    object.__setattr__(_preset["iit"], _PRESET_MARK, True)

# The same presets under the names they are exported by (``pyphi.iit3`` ...).
_ALIASES: dict[str, str] = {
    "iit3": "IIT_3_0",
    "iit4_2023": "IIT_4_0_2023",
    "iit4_2026": "IIT_4_0_2026",
}


def canonical(formalism: Any) -> str | None:
    """Return the version name that ``formalism`` selects.

    Parameters
    ----------
    formalism : str, mapping, or None
        A version name (``"IIT_3_0"``), the name a preset is exported under
        (``"iit3"``), or a preset itself (``pyphi.iit3``), or an unmodified
        copy of one. Names are matched without regard to case.

    Returns
    -------
    str or None
        The version name, a key of ``by_name``. None if ``formalism`` is None.

    Raises
    ------
    ValueError
        If ``formalism`` selects no known version, or is a mapping that
        differs from the preset of the version it names.
    """
    if formalism is None:
        return None
    if isinstance(formalism, Mapping):
        name = getattr(formalism.get("iit"), "version", None)
    else:
        name = _ALIASES.get(str(formalism).lower(), str(formalism).upper())
    preset = by_name.get(name) if isinstance(name, str) else None
    if preset is None:
        valid = ", ".join(sorted(by_name))
        raise ValueError(f"unknown formalism {formalism!r}; expected one of: {valid}")
    if isinstance(formalism, Mapping) and dict(formalism) != dict(preset):
        raise ValueError(
            f"formalism= selects a published version of IIT by its preset, but "
            f"this mapping differs from the {name} preset. To compute with "
            "modified settings, apply them with pyphi.config.override(**settings) "
            "and leave formalism unset."
        )
    return name


def _keep_strategy(iit: Any, current: Any) -> Any:
    """Return ``iit`` with the current strategy options if it is a preset's.

    Parameters
    ----------
    iit : IITConfig
        The IIT sub-namespace about to be applied.
    current : IITConfig
        The IIT sub-namespace currently applied.

    Returns
    -------
    IITConfig
        When ``iit`` is the ``"iit"`` entry of a preset (a copied or
        unpickled preset counts), a copy carrying ``current``'s options that
        choose how a quantity is computed rather than its value
        (``relation_computation``); otherwise ``iit`` unchanged, so an
        IITConfig built with ``dataclasses.replace`` or the constructor
        applies as given, even when its values equal a preset's.
    """
    if not getattr(iit, _PRESET_MARK, False):
        return iit
    return replace(iit, **{name: getattr(current, name) for name in _STRATEGY_FIELDS})


def use(formalism: Any) -> AbstractContextManager[Any]:
    """Return a context manager that applies the preset ``formalism`` selects.

    Parameters
    ----------
    formalism : str, mapping, or None
        Anything :func:`canonical` accepts.

    Returns
    -------
    contextlib.AbstractContextManager
        ``config.override`` with the selected preset, or a context manager
        that changes nothing when ``formalism`` is None.

    Raises
    ------
    ValueError
        If :func:`canonical` rejects ``formalism``.
    """
    name = canonical(formalism)
    if name is None:
        return nullcontext()
    from pyphi.conf import config

    return config.override(**by_name[name])


__all__ = [
    "by_name",
    "canonical",
    "iit3",
    "iit4_2023",
    "iit4_2026",
    "use",
]
